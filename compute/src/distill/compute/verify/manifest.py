"""Write run_manifest.json (seed, hyperparameters, git commit) next to a checkpoint."""
from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

from distill.compute.verify.gates_data import MANIFEST_NAME

LOG = logging.getLogger(__name__)


def git_commit(cwd: str | Path) -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, OSError) as exc:
        LOG.error("could not read the git commit in %s: %s", cwd, exc)
        return ""


def write_manifest(output_dir: str | Path, seed: int, hyperparameters: dict, project_root: str | Path,
                   teacher: str, teacher_license: str = "") -> Path:
    """Write the manifest unless one already exists; never overwrite what the trainer recorded."""
    path = Path(output_dir) / MANIFEST_NAME
    if path.exists():
        return path
    payload = {"seed": seed, "hyperparameters": hyperparameters, "git_commit": git_commit(project_root),
               "teacher": teacher, "teacher_license": teacher_license, "captured_at": "verify-time"}
    path.write_text(json.dumps(payload, indent=2))
    LOG.info("wrote %s (captured at verify time, not by the trainer)", path)
    return path
