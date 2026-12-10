"""The trainer writes run_manifest.json at launch, and the verify gates accept what it wrote."""
from __future__ import annotations

import argparse
import json

from distill.compute.training.backends.run_manifest import MANIFEST_NAME, hyperparameters_from_args, write_run_manifest
from distill.compute.verify import gates_data as gd
from distill.compute.verify import gates_model as gm
from distill.compute.verify.result import PASS


def ns(**kw):
    base = dict(seed=42, teacher="t", student="s", dataset="d", kd_temp=2.0, epochs=3, lora_r=8)
    return argparse.Namespace(**{**base, **kw})


def test_manifest_has_what_the_gates_need(tmp_path):
    write_run_manifest(tmp_path, ns(ce_alpha=0.3), backend="mlx")
    m = json.loads((tmp_path / MANIFEST_NAME).read_text())
    assert m["seed"] == 42 and len(m["git_commit"]) == 40 and m["captured_at"] == "launch"
    assert m["hyperparameters"]["temperature"] == 2.0 and m["hyperparameters"]["alpha"] == 0.3
    assert gd.check_manifest(str(tmp_path)).status == PASS
    assert gm.check_kd_settings(gd.load_manifest(str(tmp_path))).status == PASS


def test_alpha_attribute_wins_over_ce_alpha():
    assert hyperparameters_from_args(ns(alpha=0.5, ce_alpha=0.9))["alpha"] == 0.5


def test_trainer_overwrites_a_stale_manifest(tmp_path):
    (tmp_path / MANIFEST_NAME).write_text('{"seed": 1}')
    write_run_manifest(tmp_path, ns(seed=99), backend="mlx")
    assert json.loads((tmp_path / MANIFEST_NAME).read_text())["seed"] == 99


def test_missing_alpha_is_left_out_not_invented(tmp_path):
    write_run_manifest(tmp_path, ns(), backend="unsloth")
    assert "alpha" not in json.loads((tmp_path / MANIFEST_NAME).read_text())["hyperparameters"]
    assert gm.check_kd_settings(gd.load_manifest(str(tmp_path))).status != PASS


def test_sft_writes_manifest_next_to_run_and_checkpoint():
    import inspect

    from distill.compute.training.backends import sft
    src = inspect.getsource(sft.main)
    assert 'write_run_manifest(output_dir, args, backend="sft")' in src
    assert 'write_run_manifest(sft_dir, args, backend="sft")' in src
