"""Subprocess streaming and progress-bar helpers for the distillation dashboard."""
from __future__ import annotations

import logging
from distill.infra.paths import project_dir
import subprocess
import sys
from pathlib import Path

from .progress import parse_progress_from_log as _parse_progress_from_log  # noqa: F401
from .progress import progress_bar_html as _progress_bar_html  # noqa: F401

logger = logging.getLogger(__name__)

_PROJECT_ROOT = str(project_dir())

def _run_streaming(cmd: list[str]):
    """
    Run a subprocess and yield the accumulated stdout+stderr output after each
    line, so Gradio can stream it live into a Textbox.
    Passes -u to Python for unbuffered output.
    """
    if cmd and cmd[0] == sys.executable:
        cmd = [cmd[0], "-u"] + cmd[1:]

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=_PROJECT_ROOT,
        )
        output = ""
        for line in proc.stdout:
            output += line
            yield output
        proc.wait()
        suffix = "\n✅ Finished (exit 0)" if proc.returncode == 0 else f"\n⚠ Exit code {proc.returncode}"
        yield output + suffix
    except Exception as e:
        logger.warning("_run_streaming: %s: %s", type(e).__name__, e)
        yield f"Failed to start script: {e}\n"


def _is_streaming_done(text: str) -> bool:
    """Return True when _run_streaming has emitted its final terminal line."""
    last = text.rstrip().split('\n')[-1] if text.strip() else ""
    return last.startswith("✅") or last.startswith("⚠ Exit code")
