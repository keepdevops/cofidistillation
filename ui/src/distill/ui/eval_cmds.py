"""Argv for the three eval CLIs (perplexity, benchmarks, quality), shared by every UI that runs them.

The launcher, the eval UI and the dashboard each have a different form, so every argument is
optional: ``None`` or an empty string leaves its flag out. ``student`` and ``dataset`` are also
left out when they equal the configured default, as the CLIs would use it anyway.
"""
from __future__ import annotations

import sys

from distill.infra.config import cfg

_EVAL = "distill.compute.eval"


def _text(value) -> str:
    return str(value).strip() if value is not None else ""


def _base(module: str, output_dir, backend, checkpoint, student, dataset) -> list[str]:
    cmd = [sys.executable, "-m", f"{_EVAL}.{module}", _text(output_dir)]
    if _text(backend):
        cmd += ["--backend", _text(backend)]
    if _text(checkpoint):
        cmd += ["--checkpoint", _text(checkpoint)]
    if _text(student) and _text(student) != cfg.models.open_student:
        cmd += ["--student", _text(student)]
    if _text(dataset) and _text(dataset) != cfg.models.default_dataset:
        cmd += ["--dataset", _text(dataset)]
    return cmd


def _num(cmd: list[str], flag: str, value, kind=int) -> None:
    if value is not None:
        cmd += [flag, str(kind(value))]


def perplexity_cmd(output_dir, *, backend=None, checkpoint=None, student=None, dataset=None,
                   max_samples=None, max_val_samples=None, batch_size=None,
                   compare_teacher=False, teacher=None, offline=False) -> list[str]:
    cmd = _base("perplexity", output_dir, backend, checkpoint, student, dataset)
    _num(cmd, "--max_samples", max_samples)
    _num(cmd, "--max_val_samples", max_val_samples)
    _num(cmd, "--batch_size", batch_size)
    if compare_teacher:
        cmd.append("--compare_teacher")
        if _text(teacher):
            cmd += ["--teacher", _text(teacher)]
    if offline:
        cmd.append("--offline")
    return cmd


def benchmarks_cmd(output_dir, *, backend=None, checkpoint=None, student=None,
                   n_sequences=None, max_length=None, batch_size=None,
                   baseline_dir=None, threshold=None, offline=False) -> list[str]:
    cmd = _base("benchmarks", output_dir, backend, checkpoint, student, None)
    _num(cmd, "--n_sequences", n_sequences)
    _num(cmd, "--max_length", max_length)
    _num(cmd, "--batch_size", batch_size)
    if _text(baseline_dir):
        cmd += ["--baseline_dir", _text(baseline_dir)]
    _num(cmd, "--threshold", threshold, float)
    if offline:
        cmd.append("--offline")
    return cmd


def quality_cmd(output_dir, *, backend=None, checkpoint=None, student=None, dataset=None,
                n_samples=None, max_new_tokens=None, batch_size=None,
                judge=False, teacher_ppl=False, teacher=None, offline=False) -> list[str]:
    cmd = _base("quality", output_dir, backend, checkpoint, student, dataset)
    _num(cmd, "--n_samples", n_samples)
    _num(cmd, "--max_new_tokens", max_new_tokens)
    _num(cmd, "--batch_size", batch_size)
    if judge:
        cmd.append("--judge")
    if teacher_ppl:
        cmd.append("--judge-teacher-ppl")
    if (judge or teacher_ppl) and _text(teacher):
        cmd += ["--teacher", _text(teacher)]
    if offline:
        cmd.append("--offline")
    return cmd
