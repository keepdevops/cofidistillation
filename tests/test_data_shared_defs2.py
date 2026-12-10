"""Split preference, the MLX weights glob and the registry platform lists are each defined once."""
from __future__ import annotations

import ast

import pytest

from distill.data.pipeline import SPLIT_PREFERENCE, pick_train_split
from distill.infra import registry as reg
from distill.infra.artifacts import MLX_WEIGHTS_GLOB
from distill.infra.paths import project_dir

ROOT = project_dir()
SOURCES = [p for pkg in ("data", "compute", "ui") for p in (ROOT / pkg / "src").rglob("*.py")]


def _nodes(path, kind):
    return [n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, kind)]


@pytest.mark.parametrize("splits,expected", [
    (["test", "train", "train_sft"], "train"),
    (["validation", "train_gen", "train_sft"], "train_sft"),
    (["test", "train_gen"], "train_gen"),
    (["validation", "test"], "validation"),
])
def test_pick_train_split(splits, expected):
    assert pick_train_split({s: s for s in splits}) == expected


def test_pick_train_split_leaves_a_plain_dataset_alone():
    plain = [1, 2, 3]
    assert pick_train_split(plain) is plain


def test_split_preference_is_spelled_once():
    offenders = [f"{p.relative_to(ROOT)}:{n.lineno}" for p in SOURCES for n in _nodes(p, ast.Tuple)
                 if tuple(getattr(e, "value", None) for e in n.elts) == SPLIT_PREFERENCE and p.name != "pipeline.py"]
    assert not offenders, offenders


def test_mlx_weights_glob_is_spelled_once():
    offenders = [f"{p.relative_to(ROOT)}:{n.lineno}" for p in SOURCES if p.name != "artifacts.py"
                 for n in _nodes(p, ast.Constant) if n.value == MLX_WEIGHTS_GLOB]
    assert not offenders, offenders


def test_registry_platform_lists_are_named():
    tree = ast.parse((ROOT / "data/src/distill/infra/registry.py").read_text())
    definitions = {id(n.value) for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id.startswith("ANY_")}
    offenders = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.List) and id(n) not in definitions
                 and [getattr(e, "value", None) for e in n.elts] in (reg.ANY_TRAIN_DEVICE, reg.ANY_EXPORT_DEVICE)]
    assert not offenders, offenders
