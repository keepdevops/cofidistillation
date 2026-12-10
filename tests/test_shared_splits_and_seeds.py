"""Training and every eval must hold out the same validation rows; seeds and thermal limits come from cfg."""
from __future__ import annotations

import sys

import pytest

from distill.infra.config import cfg


def test_one_split_helper_gives_the_same_rows():
    from datasets import Dataset
    from distill.data.pipeline import split_train_val
    ds = Dataset.from_dict({"x": list(range(500))})
    a, b = split_train_val(ds), split_train_val(ds)
    assert a["test"]["x"] == b["test"]["x"] and len(a["test"]) == round(500 * cfg.eval.val_size)


def test_eval_and_training_cli_defaults_agree(monkeypatch):
    import importlib
    got = {}
    for name, flag, argv in (("distill.compute.eval.perplexity", "val_size", ["prog", "out"]),
                             ("distill.compute.eval.quality", "val_size", ["prog", "out"]),
                             ("distill.compute.training.backends.minillm", "eval_split", ["prog"])):
        monkeypatch.setattr(sys, "argv", argv)
        got[name] = vars(importlib.import_module(name).parse_args())[flag]
    assert set(got.values()) == {cfg.eval.val_size}, got


def test_no_module_splits_with_its_own_seed():
    """Splitting must go through split_train_val, not a literal train_test_split(... seed=N)."""
    from distill.infra.paths import project_dir
    offenders = [
        str(p.relative_to(project_dir()))
        for p in (project_dir() / "compute" / "src").rglob("*.py")
        if "train_test_split(" in p.read_text()
    ]
    assert not offenders, f"use distill.data.pipeline.split_train_val: {offenders}"


@pytest.mark.parametrize("module", [
    "distill.compute.training.backends.minillm", "distill.compute.training.backends.mlx",
    "distill.compute.training.backends.sft", "distill.compute.training.backends.unsloth",
])
def test_trainer_seed_comes_from_cfg(module, monkeypatch):
    import importlib
    monkeypatch.setattr(sys, "argv", ["prog"])
    assert vars(importlib.import_module(module).parse_args())["seed"] == cfg.training.seed


def test_thermal_cli_follows_cfg():
    from distill.compute.monitoring import thermal
    ns = thermal.build_parser().parse_args(["--watch", "x"])
    assert (ns.threshold, ns.interval) == (cfg.thermal.threshold_celsius, cfg.thermal.interval_seconds)
