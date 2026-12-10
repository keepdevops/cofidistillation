"""A module-level wrapper must not shadow the shared setup_logging it delegates to (it once called itself)."""
from __future__ import annotations

import ast
import logging

from distill.compute.orchestration import arg_parser
from distill.infra.paths import project_dir


def test_agent_setup_logging_delegates(monkeypatch):
    seen = []
    monkeypatch.setattr(arg_parser.logging_setup, "setup_logging", lambda level, datefmt=None: seen.append((level, datefmt)))
    arg_parser.setup_logging(False)
    arg_parser.setup_logging(True)
    assert seen == [(logging.INFO, arg_parser.logging_setup.LOG_DATE_FORMAT), (logging.DEBUG, arg_parser.logging_setup.LOG_DATE_FORMAT)]


def test_no_module_shadows_an_imported_setup_logging():
    offenders = []
    for pkg in ("data", "compute", "ui"):
        for p in (project_dir() / pkg / "src").rglob("*.py"):
            tree = ast.parse(p.read_text())
            imported = {a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
            offenders += [f"{p.name}:{n.name}" for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in imported]
    assert not offenders, offenders
