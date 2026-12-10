"""One argv builder per eval CLI, shared by the launcher, the eval UI and the dashboard."""
from __future__ import annotations

import sys

from distill.infra.config import cfg
from distill.ui import eval_cmds as e

PY = [sys.executable, "-m"]


def test_perplexity_minimal_and_full():
    assert e.perplexity_cmd(" out ") == [*PY, "distill.compute.eval.perplexity", "out"]
    cmd = e.perplexity_cmd("out", backend="mlx", checkpoint="ck", student="s/x", dataset="d/y", max_samples=5,
                           max_val_samples=7, batch_size=2, compare_teacher=True, teacher=" t ", offline=True)
    assert cmd[4:] == ["--backend", "mlx", "--checkpoint", "ck", "--student", "s/x", "--dataset", "d/y",
                       "--max_samples", "5", "--max_val_samples", "7", "--batch_size", "2",
                       "--compare_teacher", "--teacher", "t", "--offline"]


def test_default_student_and_dataset_are_left_out():
    cmd = e.quality_cmd("out", student=cfg.models.open_student, dataset=cfg.models.default_dataset)
    assert "--student" not in cmd and "--dataset" not in cmd


def test_quality_teacher_only_with_judge():
    assert "--teacher" not in e.quality_cmd("o", teacher="t")
    assert e.quality_cmd("o", judge=True, teacher="t")[-3:] == ["--judge", "--teacher", "t"]
    assert "--judge-teacher-ppl" in e.quality_cmd("o", teacher_ppl=True, teacher="t")


def test_benchmarks_threshold_is_a_float_and_baseline_optional():
    cmd = e.benchmarks_cmd("o", n_sequences=500, threshold=15, baseline_dir=" ")
    assert cmd[-4:] == ["--n_sequences", "500", "--threshold", "15.0"] and "--baseline_dir" not in cmd
