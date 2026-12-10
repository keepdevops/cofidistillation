"""Dataset inspection, remapping, and loading helpers for expert pipeline."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from distill.infra.artifacts import HF_DATASET_DIR, REMAPPED_FILE

LOG = logging.getLogger(__name__)

_INSTRUCTION_CANDIDATES = [
    "instruction", "question", "query", "prompt", "input", "text",
    "problem", "task", "request",
]
_OUTPUT_CANDIDATES = [
    "output", "answer", "response", "completion", "target", "label",
    "solution", "reply",
]
_INPUT_CANDIDATES = [
    "input", "context", "passage", "document", "background",
]


def _guess_columns(cols: list[str]) -> dict[str, str | None]:
    """Heuristically map dataset columns to instruction/input/output."""
    cols_lower = {c.lower(): c for c in cols}

    def pick(candidates):
        for c in candidates:
            if c in cols_lower:
                return cols_lower[c]
        return None

    instruction = pick(_INSTRUCTION_CANDIDATES)
    output = pick(_OUTPUT_CANDIDATES)
    input_col = None
    for c in _INPUT_CANDIDATES:
        if c in cols_lower and cols_lower[c] != instruction:
            input_col = cols_lower[c]
            break
    return {"instruction": instruction, "output": output, "input": input_col}


def _load_any_dataset(dataset_arg: str, project_dir: Path | None = None):
    """Load a dataset from: HF disk dir, JSONL file, or HF Hub ID."""
    from datasets import load_from_disk, load_dataset as hf_load

    p = Path(dataset_arg)

    if not p.is_absolute() and not p.exists() and project_dir is not None:
        alt = project_dir / dataset_arg.lstrip("./")
        if alt.exists():
            p = alt

    if p.exists():
        if p.is_dir():
            hf_sub = p / HF_DATASET_DIR
            jsonl_sub = next(p.glob("*.jsonl"), None)
            if hf_sub.exists():
                LOG.info("Loading HF disk dataset: %s", hf_sub)
                ds = load_from_disk(str(hf_sub))
            elif (p / "dataset_info.json").exists():
                LOG.info("Loading HF disk dataset: %s", p)
                ds = load_from_disk(str(p))
            elif jsonl_sub is not None:
                LOG.info("Loading JSONL from dir: %s", jsonl_sub)
                ds = hf_load("json", data_files=str(jsonl_sub), split="train")
            else:
                LOG.info("Loading HF disk dataset: %s", p)
                ds = load_from_disk(str(p))
        elif p.suffix in (".jsonl", ".json"):
            LOG.info("Loading JSONL: %s", p)
            ds = hf_load("json", data_files=str(p), split="train")
        else:
            raise ValueError(f"Unsupported local file type: {p}")
    else:
        LOG.info("Loading HF Hub dataset: %s", dataset_arg)
        ds = hf_load(dataset_arg, trust_remote_code=True)

    if hasattr(ds, "keys"):
        splits = list(ds.keys())
        for preferred in ("train", "train_sft", "train_gen"):
            if preferred in splits:
                ds = ds[preferred]
                break
        else:
            ds = ds[splits[0]]
    return ds


def cmd_inspect(args, project_dir: Path | None = None) -> None:
    """Load dataset, print columns + preview rows as JSON to stdout."""
    import argparse
    ds = _load_any_dataset(args.dataset, project_dir)

    cols = list(ds.column_names)
    guessed = _guess_columns(cols)
    preview = [dict(row) for row in ds.select(range(min(3, len(ds))))]
    for row in preview:
        for k, v in row.items():
            if isinstance(v, str) and len(v) > 200:
                row[k] = v[:200] + "…"

    result = {
        "columns": cols,
        "n_rows": len(ds),
        "guessed": guessed,
        "preview": preview,
    }
    import sys
    print(json.dumps(result, ensure_ascii=False, indent=2))


def cmd_remap(args, project_dir: Path | None = None) -> None:
    """Remap columns and save as local HF dataset."""
    ds = _load_any_dataset(args.dataset, project_dir)

    if args.max_samples and len(ds) > args.max_samples:
        LOG.info("Truncating to %d samples", args.max_samples)
        ds = ds.select(range(args.max_samples))

    instruction_col = args.instruction_col
    output_col = args.output_col
    input_col = getattr(args, "input_col", None) or None

    missing = [c for c in [instruction_col, output_col] if c and c not in ds.column_names]
    if missing:
        raise ValueError(f"Columns not found in dataset: {missing}. Available: {ds.column_names}")

    def remap(row):
        return {
            "instruction": str(row[instruction_col]) if instruction_col else "",
            "output": str(row[output_col]) if output_col else "",
            "input": str(row[input_col]) if input_col and input_col in row else "",
        }

    LOG.info("Remapping columns: instruction=%s  output=%s  input=%s",
             instruction_col, output_col, input_col)
    remapped = ds.map(remap, remove_columns=ds.column_names)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    remapped.save_to_disk(str(output_dir))
    LOG.info("Saved %d rows → %s", len(remapped), output_dir)

    jsonl_path = output_dir / REMAPPED_FILE
    with open(jsonl_path, "w") as f:
        for row in remapped:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    LOG.info("JSONL copy → %s", jsonl_path)
