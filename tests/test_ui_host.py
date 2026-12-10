"""Every Gradio app binds to cfg.services.ui_host; the loopback literal lives only in config."""
from __future__ import annotations

import ast

from distill.infra import config
from distill.infra.paths import project_dir


def test_default_is_loopback_and_env_overrides(monkeypatch):
    monkeypatch.delenv("DISTILL_UI_HOST", raising=False)
    assert config.ServiceConfig().ui_host == "127.0.0.1"
    monkeypatch.setenv("DISTILL_UI_HOST", "0.0.0.0")
    assert config.ServiceConfig().ui_host == "0.0.0.0"


def test_no_hardcoded_bind_address_in_ui():
    offenders = []
    for path in (project_dir() / "ui" / "src").rglob("*.py"):
        if path.name == "ports.py":      # probes a local port; not a bind address
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        docs = {id(n.body[0].value) for n in ast.walk(tree)
                if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body
                and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and n.value == "127.0.0.1" and id(n) not in docs:
                offenders.append(f"{path.relative_to(project_dir())}:{n.lineno}")
    assert not offenders, "use cfg.services.ui_host:\n  " + "\n  ".join(offenders)
