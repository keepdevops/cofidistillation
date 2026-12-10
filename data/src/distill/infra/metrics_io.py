"""
Shared loading of HuggingFace Trainer metrics: trainer_state.json + metrics.jsonl.
Also: robust load_trainer_state() for watchdog and dashboards.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterator
from distill.infra.artifacts import METRICS_FILE, TRAINER_STATE_FILE

logger = logging.getLogger(__name__)


def append_jsonl(path: str | Path, row: Any, *, make_parents: bool = False) -> None:
    """Append ``row`` as one JSON line. ``make_parents`` creates the file's folder first; OSError propagates."""
    path = Path(path)
    if make_parents:
        path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def iter_jsonl(path: str | Path, *, label: str = "iter_jsonl", limit: int | None = None,
               errors: str | None = None) -> Iterator[Any]:
    """Yield each JSON value in a JSONL file. Blank lines are skipped; bad lines are logged and skipped.

    ``limit`` caps the number of raw lines read (blank ones included); ``errors`` is passed to ``open``.
    OSError propagates so each caller can decide how to treat an unreadable file.
    """
    with open(path, errors=errors) as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("%s: %s: %s", label, type(exc).__name__, exc)


def load_trainer_state(output_dir: str | Path):
    """
    Read trainer_state.json. Returns None if missing, invalid JSON, or log_history
    is not a list (same rules as training_watchdog).
    """
    path = Path(output_dir) / TRAINER_STATE_FILE
    if not path.exists():
        return None
    try:
        with open(path) as f:
            state = json.load(f)
        if not isinstance(state.get("log_history"), list):
            logger.warning("trainer_state.json missing or invalid log_history: %s", path)
            return None
        return state
    except json.JSONDecodeError as e:
        logger.warning("trainer_state.json parse error: %s — %s", path, e)
        return None
    except OSError as e:
        logger.warning("trainer_state.json read error: %s — %s", path, e)
        return None


def load_metrics(output_dir: str | Path):
    """
    Merge trainer_state.json log_history with metrics.jsonl (if present).
    Returns a list of dicts sorted by step.
    """
    output_dir = Path(output_dir)
    rows_by_step: dict = {}

    state_path = output_dir / TRAINER_STATE_FILE
    if state_path.exists():
        try:
            with open(state_path) as f:
                state = json.load(f)
            for entry in state.get("log_history", []):
                step = entry.get("step")
                if step is None:
                    continue
                rows_by_step.setdefault(step, {}).update(entry)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Could not read trainer_state.json: %s", e)

    jsonl_path = output_dir / METRICS_FILE
    if jsonl_path.exists():
        try:
            for entry in iter_jsonl(jsonl_path, label="load_metrics"):
                step = entry.get("step")
                if step is None:
                    continue
                rows_by_step.setdefault(step, {}).update(entry)
        except OSError as e:
            logger.warning("Could not read metrics.jsonl: %s", e)

    return [rows_by_step[s] for s in sorted(rows_by_step)]
