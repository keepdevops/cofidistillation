"""Run a subprocess and stream its output into a Gradio textbox."""
from __future__ import annotations

import logging
import subprocess
import sys
from collections.abc import Callable, Iterator

logger = logging.getLogger(__name__)


def stream_command(
    cmd: list[str],
    *,
    cwd: str | None = None,
    prefix: str = "",
    done: str = "\n✅ Done.",
    failed: str = "\n❌ Process exited with code {code}.",
    error: str = "\n❌ Error: {exc}",
    unbuffered: bool = False,
    on_proc: Callable[[subprocess.Popen | None], None] | None = None,
    on_done: Callable[[], None] | None = None,
) -> Iterator[str]:
    """Run *cmd* and yield the accumulated stdout+stderr after every line.

    The last yield carries *done* (exit 0) or *failed* (``{code}`` = exit code). A failure to start
    or read the process is logged and yielded as *error* (``{exc}`` = the exception).
    ``on_proc`` receives the process once started and ``None`` when it ends (so a Stop button can
    reach it); ``on_done`` always runs at the end. ``unbuffered`` adds ``-u`` to a Python command.
    """
    if unbuffered and cmd and cmd[0] == sys.executable:
        cmd = [cmd[0], "-u", *cmd[1:]]
    logger.info("Running: %s", " ".join(cmd))
    output = prefix
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=cwd,
        )
        if on_proc:
            on_proc(proc)
        for line in proc.stdout:
            output += line
            yield output
        proc.wait()
        yield output + (done if proc.returncode == 0 else failed.format(code=proc.returncode))
    except Exception as exc:
        logger.error("Subprocess error (%s): %s", cmd[:3], exc, exc_info=True)
        yield output + error.format(exc=exc)
    finally:
        if on_proc:
            on_proc(None)
        if on_done:
            on_done()
