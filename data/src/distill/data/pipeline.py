"""
Shared data pipeline utilities for distillation scripts.

Centralises dataset loading, prompt formatting, tokenization, and quality
filtering so that all scripts behave consistently.
"""

from distill.infra.config import cfg
from distill.infra.paths import project_dir
import os
import re
from pathlib import Path

from .pipeline_format import (  # noqa: F401 — re-exported for all callers
    _detect_schema, _extract_pair,
    format_prompt_only, format_prompt_full, format_multiturn_full, pretokenize,
)
from distill.infra.artifacts import MAGPIE_RAW_FILE, REMAPPED_FILE
from distill.infra.cli_common import DATASETS_OFFLINE_VAR, datasets_cache_dir, hf_datasets_offline

REFUSAL_PATTERNS = [
    r"(?i)I(?:'m| am) sorry,?\s+(?:but\s+)?I (?:can'?t|cannot|am unable to)",
    r"(?i)I (?:can'?t|cannot) (?:help|assist|provide|do)",
    r"(?i)As an AI(?: language model| assistant)?,?\s+I (?:can'?t|cannot|don't|do not)",
    r"(?i)I'?m not (?:able|allowed|programmed) to",
    r"(?i)I don'?t have (?:the ability|access|permission)",
    r"(?i)I cannot (and will not|fulfil)",
]

NOISE_PATTERNS = [
    r"(?i)^\s*N/?A\s*$",
    r"(?i)^\s*none\.?\s*$",
    r"(?i)^\s*I don'?t know\.?\s*$",
    r"(?i)^\s*\[.*?\]\s*$",
]

_REFUSAL_RE = [re.compile(p) for p in REFUSAL_PATTERNS]
_NOISE_RE   = [re.compile(p) for p in NOISE_PATTERNS]


def is_refusal(text: str) -> bool:
    """Return True if text matches any refusal pattern."""
    return any(r.search(text) for r in _REFUSAL_RE)


def is_noise(text: str) -> bool:
    """Return True if text matches any noise/degenerate-output pattern."""
    return any(r.search(text) for r in _NOISE_RE)


def distinct2(text: str) -> float:
    """Distinct-2: fraction of unique bigrams (0 = fully repetitive, 1 = all unique)."""
    tokens = text.lower().split()
    bigrams = list(zip(tokens, tokens[1:]))
    if not bigrams:
        return 0.0
    return len(set(bigrams)) / len(bigrams)


def ngrams(tokens: list[str], n: int) -> set[str]:
    """Word n-grams as space-joined strings (for Jaccard near-dup checks)."""
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def jaccard(a: str, b: str, n: int = 3) -> float:
    """Jaccard similarity of word n-gram sets between two strings."""
    ta, tb = a.lower().split(), b.lower().split()
    na, nb = ngrams(ta, n), ngrams(tb, n)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    return len(na & nb) / len(na | nb)


def split_train_val(dataset, val_size: float | None = None):
    """Hold out the validation rows. Training and every eval call this, so they agree on the rows."""
    return dataset.train_test_split(
        test_size=cfg.eval.val_size if val_size is None else val_size,
        seed=cfg.eval.val_split_seed,
    )


# Split names to take, in order, from a dataset that has several.
SPLIT_PREFERENCE = ("train", "train_sft", "train_gen")


def pick_train_split(ds):
    """The training split of a ``DatasetDict`` (first of SPLIT_PREFERENCE present, else the first split); a plain dataset is returned as is."""
    if not hasattr(ds, "keys"):
        return ds
    splits = list(ds.keys())
    for preferred in SPLIT_PREFERENCE:
        if preferred in splits:
            return ds[preferred]
    return ds[splits[0]]


def load_dataset_for_args(args, offline: bool):
    """The ``--dataset`` split a trainer or eval CLI asked for, capped at ``--max_samples``, using the datasets cache."""
    return load_dataset_split(args.dataset, args.max_samples, datasets_cache_dir(args), offline)


def load_validated_dataset(args, offline: bool, logger):
    """``load_dataset_for_args`` followed by the schema check every trainer runs on its training split."""
    dataset = load_dataset_for_args(args, offline)
    validate_dataset_schema(dataset, args.dataset, logger=logger)
    return dataset


def load_dataset_split(dataset_path, max_samples=None, cache_dir=None, offline=False):
    """Load HF dataset train split. Handles local disk, HF hub, and offline/air-gap mode.

    Args:
        dataset_path: HF hub ID (e.g. 'tatsu-lab/alpaca') or path to saved dataset on disk.
        max_samples:  If set, truncate to this many samples.
        cache_dir:    HF cache directory override.
        offline:      If True, never hit the network (air-gap mode).

    Returns:
        HF Dataset (train split).
    """
    dataset_p = Path(dataset_path)
    if not dataset_p.is_absolute() and not dataset_p.exists():
        _root = project_dir()
        _alt = _root / dataset_path.lstrip("./")
        if _alt.exists():
            dataset_p = _alt

    if not dataset_p.exists():
        candidates = [
            dataset_p.parent / "cot_data.jsonl",
            dataset_p.parent / REMAPPED_FILE,
            dataset_p.parent / MAGPIE_RAW_FILE,
            dataset_p.with_suffix(".jsonl"),
            dataset_p.parent / (dataset_p.name + ".jsonl"),
        ]
        for c in candidates:
            if c.exists() and c.stat().st_size > 0:
                import logging as _logging
                _logging.getLogger(__name__).info(
                    "HF dataset dir not found; loading from JSONL fallback: %s", c
                )
                from datasets import load_dataset as _ld
                ds = _ld("json", data_files=str(c), split="train")
                if max_samples and len(ds) > max_samples:
                    ds = ds.select(range(max_samples))
                return ds

    _is_local_path = (
        dataset_path.startswith("./")
        or dataset_path.startswith("/")
        or dataset_p.exists()
    )

    if dataset_p.exists():
        from datasets import load_from_disk
        ds = load_from_disk(str(dataset_p))
    elif _is_local_path:
        raise FileNotFoundError(
            f"Local dataset path not found: '{dataset_p}'. "
            "Run the Remap or CoT step first to generate the dataset."
        )
    elif offline or os.environ.get(DATASETS_OFFLINE_VAR) == "1":
        try:
            from datasets import load_dataset as _load_dataset
            with hf_datasets_offline():
                ds = _load_dataset(dataset_path, split="train", cache_dir=cache_dir)
            if max_samples and len(ds) > max_samples:
                ds = ds.select(range(max_samples))
            return ds
        except Exception as e:
            import logging as _logging
            _logging.getLogger(__name__).warning(
                "HF offline cache load failed (%s), falling back to disk cache", e
            )
        cache_candidates = [
            Path("datasets_cache") / dataset_path.replace("/", "___"),
            Path("scripts/datasets_cache") / dataset_path.replace("/", "___"),
            Path("airgap_bundle/datasets_cache") / dataset_path.replace("/", "__"),
        ]
        for c in cache_candidates:
            if c.exists():
                from datasets import load_from_disk
                ds = load_from_disk(str(c))
                break
        else:
            raise FileNotFoundError(
                f"Offline mode: '{dataset_path}' not found in cache. "
                "Run scripts/cache_datasets.py first."
            )
    else:
        from datasets import load_dataset
        ds = load_dataset(dataset_path, cache_dir=cache_dir)

    ds = pick_train_split(ds)

    if max_samples and len(ds) > max_samples:
        ds = ds.select(range(max_samples))

    return ds


DATASET_HELP = (
    "HF dataset ID (default: tatsu-lab/alpaca). Auto-detected schemas:\n"
    "  alpaca   — tatsu-lab/alpaca, bigcode/self-oss-instruct-sc2-exec-filter-50k\n"
    "  sharegpt — teknium/OpenHermes-2.5\n"
    "  messages — HuggingFaceH4/no_robots\n"
    "  dpo      — argilla/distilabel-capybara-dpo-7k-binarized\n"
    "  guanaco  — mlabonne/guanaco-llama2-1k"
)


def validate_dataset_schema(dataset, dataset_name="", n_check=3, logger=None):
    """Verify schema compatibility on the first n_check examples before training starts.

    Detects the schema, extracts prompt+response, and warns if either is empty.
    Returns True if all checked examples are valid, False otherwise.
    """
    import logging
    log = logger or logging.getLogger(__name__)

    n = min(n_check, len(dataset))
    schema = None
    ok = True
    for i in range(n):
        ex = dataset[i]
        schema = _detect_schema(ex)
        prompt, response = _extract_pair(ex)
        if not prompt or not response:
            log.warning(
                "Schema check [%d/%d]: schema=%s — empty %s. "
                "Check field names for dataset '%s'.",
                i + 1, n, schema,
                "prompt" if not prompt else "response",
                dataset_name,
            )
            ok = False

    if ok and schema:
        log.info("Dataset schema OK: %s (%d/%d examples validated)", schema, n, n)
    return ok


