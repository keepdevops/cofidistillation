"""A fake `mactop` for the thermal tests: fast, deterministic, hardware-independent.

Real `mactop --headless` takes ~3 s per call and only exists on Apple Silicon with
Homebrew. This writes an executable that prints mactop's JSON shape and points
both lookups at it (the hard-coded MACTOP_BIN in thermal_structured, and the bare
`mactop` that ThermalAgent runs via PATH). A context manager rather than a pytest
fixture so the self-running `python tests/test_*.py` mode works too.
"""
from __future__ import annotations

import json
import os
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def fake_mactop(cpu: float = 45.0, gpu: float = 40.0, soc: float = 45.0,
                total_power: float = 12.5):
    payload = [{"soc_metrics": {
        "cpu_temp": cpu, "gpu_temp": gpu, "soc_temp": soc,
        "cpu_power": 0.0, "gpu_power": 0.1, "total_power": total_power,
    }}]
    from distill.compute.monitoring import thermal_structured

    old_bin, old_path = thermal_structured.MACTOP_BIN, os.environ.get("PATH", "")
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "mactop"
        script.write_text(f"#!/bin/sh\ncat <<'EOF'\n{json.dumps(payload)}\nEOF\n")
        script.chmod(script.stat().st_mode | stat.S_IXUSR)
        thermal_structured.MACTOP_BIN = str(script)
        os.environ["PATH"] = f"{tmp}{os.pathsep}{old_path}"
        try:
            yield script
        finally:
            thermal_structured.MACTOP_BIN = old_bin
            os.environ["PATH"] = old_path
