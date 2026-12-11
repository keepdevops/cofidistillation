"""Write run_manifest.json at training launch: seed, hyperparameters and the exact git commit.

Written when the run starts, so a crashed run still records how it was started.
``distill.compute.verify`` reads it for the reproducibility and KD-settings gates.
"""
from __future__ import annotations

import json
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path

LOG = logging.getLogger(__name__)

MANIFEST_NAME = "run_manifest.json"

# manifest key -> argparse attributes that can hold it, first one present wins
_HYPERPARAMETERS = {
    "temperature": ("kd_temp", "temperature"),
    "alpha": ("alpha", "ce_alpha"),
    "epochs": ("epochs",),
    "learning_rate": ("learning_rate",),
    "batch_size": ("batch_size",),
    "lora_r": ("lora_r",),
    "max_samples": ("max_samples",),
}


def _git(*cmd: str) -> str | None:
    try:
        return subprocess.run(["git", *cmd], cwd=Path(__file__).parent, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, OSError) as exc:
        LOG.error("git %s failed: %s", " ".join(cmd), exc)
        return None


def hyperparameters_from_args(args) -> dict:
    found = {}
    for key, attrs in _HYPERPARAMETERS.items():
        value = next((getattr(args, a) for a in attrs if getattr(args, a, None) is not None), None)
        if value is not None:
            found[key] = value
    return found


def write_run_manifest(output_dir, args, backend: str, hyperparameters: dict | None = None,
                       captured_at: str = "launch", overwrite: bool = True) -> Path:
    """Record this run in ``{output_dir}/run_manifest.json``.

    A trainer overwrites any manifest left by an earlier run in the same folder; the verify
    hook passes ``overwrite=False`` so it never replaces what the trainer recorded.
    """
    path = Path(output_dir) / MANIFEST_NAME
    if path.exists() and not overwrite:
        return path
    commit = _git("rev-parse", "HEAD") or ""
    manifest = {
        "seed": getattr(args, "seed", None),
        "hyperparameters": hyperparameters if hyperparameters is not None else hyperparameters_from_args(args),
        "git_commit": commit,
        "git_dirty": bool(_git("status", "--porcelain")),
        "backend": backend,
        "teacher": getattr(args, "teacher", None),
        "student": getattr(args, "student", None),
        "dataset": str(getattr(args, "dataset", "")),
        "teacher_license": str(getattr(args, "teacher_license", "") or "").strip(),
        "captured_at": captured_at,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "args": {k: v for k, v in vars(args).items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, default=str))
    LOG.info("wrote %s (captured at %s)", path, captured_at)
    return path
