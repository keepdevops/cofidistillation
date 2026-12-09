"""Subprocess streaming and progress-bar helpers for the distillation dashboard."""
from __future__ import annotations

import logging
from distill.infra.paths import project_dir
from pathlib import Path

from .streaming import stream_command
from .progress import parse_progress_from_log as _parse_progress_from_log  # noqa: F401
from .progress import progress_bar_html as _progress_bar_html  # noqa: F401

logger = logging.getLogger(__name__)

_PROJECT_ROOT = str(project_dir())

def _run_streaming(cmd: list[str]):
    """Run a script and yield the accumulated output after each line (Python gets ``-u``)."""
    yield from stream_command(
        cmd, cwd=_PROJECT_ROOT, unbuffered=True,
        done="\n\u2705 Finished (exit 0)", failed="\n\u26a0 Exit code {code}",
        error="Failed to start script: {exc}\n",
    )


def _is_streaming_done(text: str) -> bool:
    """Return True when _run_streaming has emitted its final terminal line."""
    last = text.rstrip().split('\n')[-1] if text.strip() else ""
    return last.startswith("✅") or last.startswith("⚠ Exit code")
