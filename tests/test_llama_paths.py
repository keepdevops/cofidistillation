"""The llama.cpp tree and its models folder come from cfg.paths, not from literal paths in the sources."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from distill.infra import config
from distill.infra.paths import project_dir

OLD_ROOT = "/Users/Shared/llama"


def test_root_prefers_opt_llama_when_present(monkeypatch):
    monkeypatch.delenv("LLAMA_CPP_ROOT", raising=False)
    if not Path("/opt/llama").exists():
        pytest.skip("/opt/llama not present on this machine")
    assert config._resolve_llama_root() == Path("/opt/llama")


def test_models_dir_follows_the_root_and_the_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("LLAMA_CPP_ROOT", str(tmp_path))
    monkeypatch.delenv("LLAMA_CPP_MODELS_DIR", raising=False)
    assert config.PathConfig().llama_models_dir == tmp_path / "models"
    monkeypatch.setenv("LLAMA_CPP_MODELS_DIR", str(tmp_path / "elsewhere"))
    assert config.PathConfig().llama_models_dir == tmp_path / "elsewhere"


def test_no_hardcoded_llama_paths_in_code():
    offenders = []
    for tree in ("compute", "data", "ui"):
        for path in (project_dir() / tree / "src").rglob("*.py"):
            if path.name == "config.py":          # the one place that lists root candidates
                continue
            for n in ast.walk(ast.parse(path.read_text(), filename=str(path))):
                if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith(OLD_ROOT):
                    offenders.append(f"{path.relative_to(project_dir())}:{n.lineno} {n.value!r}")
    assert not offenders, "use cfg.paths.llama_cpp_root / llama_models_dir:\n  " + "\n  ".join(offenders)
