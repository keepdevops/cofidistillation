"""Discover teachers, students, and datasets from local caches."""
from __future__ import annotations

import logging
from pathlib import Path

from distill.infra.config import cfg
from distill.config.presets import KNOWN_DATASETS, KNOWN_STUDENTS, KNOWN_TEACHERS
from distill.infra.paths import hf_home, project_dir, scripts_dir
from distill.ui.hf_cache import is_hf_model_dir, scan_hf_hub_cache
from distill.infra.artifacts import HF_CONFIG_FILE, OUT_TORCH_DIR, SFT_CHECKPOINT_DIR

logger = logging.getLogger(__name__)

PROJECT_DIR = project_dir()
SCRIPTS_DIR = scripts_dir()

def _scan_datasets_cache(cache_root: Path) -> list[str]:
    """Return dataset IDs found in an HF datasets cache directory."""
    results = []
    if not cache_root.exists():
        return results
    try:
        for entry in sorted(cache_root.iterdir()):
            if not entry.is_dir() or not entry.name.startswith("datasets--"):
                continue
            label = entry.name[len("datasets--"):].replace("--", "/", 1)
            results.append(label)
    except PermissionError as exc:
        logger.warning("_scan_datasets_cache: %s: %s", type(exc).__name__, exc)
    return results


def _scan_local_checkpoints(search_root: Path, _max_depth: int = 5) -> list[str]:
    """Return local directories that look like HF model checkpoints.

    Bounded to _max_depth levels below search_root to avoid unbounded rglob
    over the entire filesystem when search_root is the project directory.
    """
    results = []
    if not search_root.exists():
        return results
    try:
        candidates = sorted(
            (
                p for p in search_root.rglob(HF_CONFIG_FILE)
                if len(p.relative_to(search_root).parts) <= _max_depth
            ),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for d in candidates:
            parent = d.parent
            if is_hf_model_dir(parent):
                results.append(str(parent))
    except (PermissionError, OSError) as exc:
        logger.warning("_scan_local_checkpoints: %s: %s", type(exc).__name__, exc)
    return results


def discover_gguf_teachers() -> list[str]:
    """GGUF files in the llama models folder (cfg.paths.llama_models_dir), for the expert teacher list."""
    models = cfg.paths.llama_models_dir
    if models is None or not models.exists():
        return []
    return sorted(str(p) for p in models.glob("*.gguf"))


def discover_teachers() -> list[str]:
    seen, result = set(), []
    def add(v):
        if v not in seen:
            seen.add(v); result.append(v)

    for p in _scan_local_checkpoints(PROJECT_DIR):
        add(p)

    for m, _ in scan_hf_hub_cache(hf_home() / "hub"):
        add(m)
    for m, _ in scan_hf_hub_cache(SCRIPTS_DIR / "hf_cache"):
        add(m)

    for m in KNOWN_TEACHERS:
        add(m)
    return result


def discover_students() -> list[str]:
    seen, result = set(), []
    def add(v):
        if v not in seen:
            seen.add(v); result.append(v)

    sft = PROJECT_DIR / OUT_TORCH_DIR / SFT_CHECKPOINT_DIR
    if is_hf_model_dir(sft):
        add(str(sft))

    for p in _scan_local_checkpoints(PROJECT_DIR):
        add(p)

    for m, _ in scan_hf_hub_cache(hf_home() / "hub"):
        add(m)
    for m, _ in scan_hf_hub_cache(SCRIPTS_DIR / "hf_cache"):
        add(m)

    for m in KNOWN_STUDENTS:
        add(m)
    return result


def discover_datasets() -> list[str]:
    seen, result = set(), []
    def add(v):
        if v not in seen:
            seen.add(v); result.append(v)

    for ds in _scan_datasets_cache(hf_home() / "datasets"):
        add(ds)
    for ds in _scan_datasets_cache(SCRIPTS_DIR / "datasets_cache"):
        add(ds)

    for ds in KNOWN_DATASETS:
        add(ds)
    return result


def discover_output_dirs() -> list[str]:
    result = []
    try:
        for d in sorted(PROJECT_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if d.is_dir() and not d.name.startswith(".") and d.name != "scripts":
                result.append(str(d))
    except OSError as exc:
        logger.warning("discover_output_dirs: %s: %s", type(exc).__name__, exc)
    default = str(PROJECT_DIR / OUT_TORCH_DIR)
    if default not in result:
        result.insert(0, default)
    return result
