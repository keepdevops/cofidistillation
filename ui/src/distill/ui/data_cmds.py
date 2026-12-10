"""Argv for the data tools (magpie, filter, synth), shared by the launcher and the eval UI.

Every argument is optional: ``None`` or an empty string leaves its flag out, ``False`` leaves out a
switch. The commands run the canonical ``distill.data.*`` modules.
"""
from __future__ import annotations

import sys

_DATA = "distill.data"


def _cmd(module: str, params: dict) -> list[str]:
    cmd = [sys.executable, "-m", f"{_DATA}.{module}"]
    for flag, value in params.items():
        if value is None or value == "":
            continue
        if isinstance(value, bool):
            if value:
                cmd.append(f"--{flag}")
        else:
            cmd += [f"--{flag}", str(value)]
    return cmd


def _text(value) -> str | None:
    return str(value).strip() if value is not None else None


def magpie_cmd(output_dir, *, teacher=None, domain=None, n=None, batch_size=None, backend=None,
               inst_temp=None, resp_temp=None, use_filter=False, target=None, offline=False) -> list[str]:
    return _cmd("magpie", {
        "teacher": _text(teacher), "domain": domain,
        "n": None if n is None else int(n),
        "output_dir": _text(output_dir), "backend": backend,
        "batch_size": None if batch_size is None else int(batch_size),
        "inst_temp": None if inst_temp is None else round(inst_temp, 4),
        "resp_temp": None if resp_temp is None else round(resp_temp, 4),
        "filter": bool(use_filter),
        "target": int(target) if use_filter and target and int(target) > 0 else None,
        "offline": bool(offline),
    })


def filter_cmd(dataset, output_dir, target, min_response_words, min_distinct2, offline=False) -> list[str]:
    return _cmd("filter", {
        "dataset": dataset, "output_dir": output_dir, "target": int(target),
        "min_response_words": int(min_response_words), "min_distinct2": float(min_distinct2),
        "offline": bool(offline),
    })


def synth_cmd(teacher, use_open, output_dir, n_generate, batch_size, temperature,
              seed_examples, offline=False) -> list[str]:
    return _cmd("synth", {
        "output_dir": output_dir, "n_generate": int(n_generate), "batch_size": int(batch_size),
        "temperature": float(temperature), "seed_examples": int(seed_examples),
        "open": bool(use_open),
        "teacher": None if use_open else teacher,
        "offline": bool(offline),
    })
