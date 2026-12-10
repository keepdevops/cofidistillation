"""Launcher follow-up commands: quality eval after a clean exit, skipped after a failure."""
from __future__ import annotations

import sys
import time

import distill.ui.launch.runner as runner
from distill.ui.launch.runner_launch import build_post_train_cmds
from distill.ui.launch.tabs.defaults import default_output_dir, is_default_output_dir


def _drain() -> str:
    out = []
    while not runner._log_queue.empty():
        out.append(runner._log_queue.get())
    return "".join(out)


def test_follow_up_runs_after_a_clean_exit():
    runner._proc = None
    runner._start_proc([sys.executable, "-c", "print('train')"], [[sys.executable, "-c", "print('eval')"]])
    time.sleep(2.5)
    log = _drain()
    assert "train" in log and "[follow-up]" in log and "eval" in log


def test_follow_up_is_skipped_after_a_failure():
    runner._proc = None
    runner._start_proc([sys.executable, "-c", "import sys; sys.exit(3)"], [[sys.executable, "-c", "print('EVAL-RAN')"]])
    time.sleep(2.0)
    log = _drain()
    assert "EVAL-RAN" not in log and "skipped" in log


def test_post_train_command_matches_the_agents_quality_step():
    cmd = build_post_train_cmds("MiniLLM", "MLX", True, "", "/out")[0]
    assert cmd[2:4] == ["distill.compute.eval.quality", "/out"] and "--backend" in cmd and "--student" in cmd


def test_output_dir_follows_the_recipe_but_not_a_custom_folder():
    assert default_output_dir("MiniLLM", "MLX").endswith("distilled-mlx")
    assert default_output_dir("MiniLLM", "PyTorch").endswith("distilled-minillm")
    assert default_output_dir("SFT", "MLX").endswith("distilled-minillm")
    assert is_default_output_dir(default_output_dir("MiniLLM", "MLX"))
    assert not is_default_output_dir("/data/my-run")
