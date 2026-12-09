"""Provenance helpers shared by the eval scripts.

Each eval records what *actually* ran (the resolved backend, sample counts,
dataset) next to its results, so the UI can show where a number came from and
flag comparisons between unlike runs. Results files are overwritten per run;
metrics.jsonl rows are deliberately left untouched because append_row_if_new
compares whole rows (a timestamp there would defeat the de-duplication).
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def backend_name(use_gguf: bool, use_mlx: bool) -> str:
    """Resolved backend (after auto-detection and any fall-back), not the request."""
    return "gguf" if use_gguf else ("mlx" if use_mlx else "pytorch")


def write_json(path: Path, data: dict) -> None:
    """Write JSON atomically so a crash never leaves a half-written results file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    except Exception:
        logger.error("Failed to write %s", path, exc_info=True)
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
