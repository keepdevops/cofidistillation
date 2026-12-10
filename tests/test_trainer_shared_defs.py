"""Trainer flags, LoRA target lists and the fan-control path are each defined once."""
from __future__ import annotations

import argparse
import ast

import pytest

from distill.compute import lora_targets
from distill.compute.training.backends import cli_args
from distill.infra.config import cfg
from distill.infra.paths import project_dir

SRC = project_dir() / "compute" / "src" / "distill" / "compute"


def test_common_train_args_default_from_cfg():
    p = argparse.ArgumentParser()
    cli_args.add_common_train_args(p)
    a = p.parse_args([])
    assert (a.lora_r, a.max_samples, a.seed, a.watchdog) == (
        cfg.training.lora_r, cfg.training.max_samples, cfg.training.seed, False)
    b = p.parse_args(["--lora_r", "4", "--max_samples", "9", "--seed", "7", "--watchdog"])
    assert (b.lora_r, b.max_samples, b.seed, b.watchdog) == (4, 9, 7, True)


@pytest.mark.parametrize("name", ["mlx", "sft", "minillm", "unsloth"])
def test_trainers_do_not_redeclare_the_shared_flags(name):
    tree = ast.parse((SRC / "training" / "backends" / f"{name}.py").read_text())
    flags = {n.args[0].value for n in ast.walk(tree)
             if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"
             and n.args and isinstance(n.args[0], ast.Constant)}
    assert not flags & {"--lora_r", "--max_samples", "--seed", "--watchdog"}


def test_lora_target_lists_live_in_lora_targets():
    offenders = []
    for path in SRC.rglob("*.py"):
        if path.name == "lora_targets.py":
            continue
        for n in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(n, ast.List) and n.elts and all(isinstance(e, ast.Constant) for e in n.elts):
                vals = [e.value for e in n.elts]
                if vals in (lora_targets.LORA_QV_MODULES, lora_targets.LORA_ATTENTION_MODULES):
                    offenders.append(f"{path.relative_to(SRC)}:{n.lineno} {vals}")
    assert not offenders, "import from distill.compute.lora_targets:\n  " + "\n  ".join(offenders)


def test_fan_control_cli_path_is_defined_once():
    offenders = []
    for path in SRC.rglob("*.py"):
        if path.name == "mfc.py":
            continue
        for n in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.endswith("Macs Fan Control") and "/" in n.value:
                offenders.append(f"{path.relative_to(SRC)}:{n.lineno}")
    assert not offenders, "import MFC_CLI from monitoring.mfc:\n  " + "\n  ".join(offenders)
