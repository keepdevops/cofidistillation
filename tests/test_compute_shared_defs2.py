"""HF cache env names and --backend choices are each defined once."""
from __future__ import annotations

import ast
import os

from distill.compute.backend_choices import EVAL_BACKENDS, TRAIN_BACKENDS
from distill.infra.paths import HF_DATASETS_CACHE_VAR, HF_HOME_VAR, project_dir, set_hf_cache_env

ROOT = project_dir()
SOURCES = [p for pkg in ("data", "compute", "ui") for p in (ROOT / pkg / "src").rglob("*.py")]
LISTS = {tuple(TRAIN_BACKENDS), tuple(EVAL_BACKENDS)}


def _strings(path):
    tree = ast.parse(path.read_text())
    docs = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}
    return [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs]


def test_set_hf_cache_env_sets_only_what_is_given(monkeypatch):
    monkeypatch.delenv(HF_HOME_VAR, raising=False)
    monkeypatch.delenv(HF_DATASETS_CACHE_VAR, raising=False)
    set_hf_cache_env("/a")
    assert os.environ[HF_HOME_VAR] == "/a" and HF_DATASETS_CACHE_VAR not in os.environ
    set_hf_cache_env(datasets_cache="/b")
    assert os.environ[HF_HOME_VAR] == "/a" and os.environ[HF_DATASETS_CACHE_VAR] == "/b"
    set_hf_cache_env("/c", "/d")
    assert (os.environ[HF_HOME_VAR], os.environ[HF_DATASETS_CACHE_VAR]) == ("/c", "/d")
    monkeypatch.delenv(HF_HOME_VAR); monkeypatch.delenv(HF_DATASETS_CACHE_VAR)


def test_hf_cache_variable_names_are_spelled_once():
    offenders = [f"{p.relative_to(ROOT)}:{n.lineno}" for p in SOURCES if p.name != "paths.py"
                 for n in _strings(p) if n.value in (HF_HOME_VAR, HF_DATASETS_CACHE_VAR)]
    assert not offenders, "use HF_HOME_VAR / HF_DATASETS_CACHE_VAR / set_hf_cache_env:\n  " + "\n  ".join(offenders)


def test_backend_choice_lists_are_not_repeated():
    offenders = []
    for p in SOURCES:
        if p.name == "backend_choices.py":
            continue
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, ast.List) and n.elts and all(isinstance(e, ast.Constant) for e in n.elts) \
                    and tuple(e.value for e in n.elts) in LISTS:
                offenders.append(f"{p.relative_to(ROOT)}:{n.lineno}")
    assert not offenders, "use TRAIN_BACKENDS / EVAL_BACKENDS:\n  " + "\n  ".join(offenders)
