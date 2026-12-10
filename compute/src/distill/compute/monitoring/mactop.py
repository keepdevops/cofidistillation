"""The one place that runs ``mactop`` and parses its JSON (Apple Silicon temperatures and power)."""
from __future__ import annotations

import json
import logging
import subprocess

from distill.infra.config import cfg
from distill.infra.log_once import warn_once

logger = logging.getLogger(__name__)

# Honours the MACTOP_BIN environment variable; tests point this at a fake binary.
MACTOP_BIN: str = cfg.paths.mactop_bin


class MactopError(RuntimeError):
    """mactop is missing, failed, timed out, or printed something unreadable.

    ``kind`` is one of "missing", "timeout", "failed", "unparseable"; ``stdout`` is what it printed.
    """

    def __init__(self, kind: str, message: str, stdout: str = "") -> None:
        super().__init__(message)
        self.kind = kind
        self.stdout = stdout


def _parse(stdout: str) -> dict | None:
    """Return mactop's first sample as ``{"soc_metrics": {...}, "memory": {...}, ...}``.

    Accepts the usual JSON list, a flat metrics dict, and output with log lines before the JSON.
    """
    candidates = [stdout, *reversed([ln for ln in stdout.splitlines() if ln.strip()])]
    for text in candidates:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            warn_once(logger, "mactop.parse", "mactop output is not one JSON document (%s); trying its lines", exc)
            continue
        if isinstance(data, list) and data and isinstance(data[0], dict) and "soc_metrics" in data[0]:
            return data[0]
        if isinstance(data, dict):
            return data if "soc_metrics" in data else {"soc_metrics": data}
    return None


def run_mactop(timeout: float = 10.0) -> dict:
    """Run mactop once and return its first sample. Raises MactopError."""
    cmd = [MACTOP_BIN, "--headless", "--format", "json", "--count", "1"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (FileNotFoundError, PermissionError) as exc:
        raise MactopError("missing", f"mactop not found at {MACTOP_BIN!r}: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise MactopError("timeout", f"mactop timed out after {timeout:g}s") from exc
    if proc.returncode != 0:
        raise MactopError("failed", proc.stderr.strip() or f"mactop exited with code {proc.returncode}", proc.stdout)
    sample = _parse(proc.stdout)
    if sample is None:
        raise MactopError("unparseable", f"could not parse mactop output: {proc.stdout[:200]!r}", proc.stdout)
    return sample


def read_soc_metrics(timeout: float = 10.0) -> dict:
    """Return mactop's ``soc_metrics`` dict (cpu_temp, gpu_temp, soc_temp, *_power). Raises MactopError."""
    return run_mactop(timeout)["soc_metrics"]
