"""Catch names that are used but never imported or defined in their module.

Tab builders swallow exceptions and handlers only run on user action, so a missing import
(e.g. UniversalModelLoader in dashboard_eval_ui, project_dir in magpie) passes every build
test and fails at runtime. This is a coarse pyflakes: a name counts as bound if it is
assigned, imported, defined or a parameter anywhere in the module, so it never reports a
false positive from scoping but can miss a name bound only in another function.
Run with: python -m pytest tests/test_undefined_names.py -v
"""
from __future__ import annotations

import ast
import builtins
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILTINS = set(dir(builtins))


def _bound_and_used(tree: ast.AST) -> tuple[set[str], dict[str, int], bool]:
    bound: set[str] = set()
    used: dict[str, int] = {}
    star = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name == "*":
                    star = True
                bound.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bound.update(node.names)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            bound.add(node.rest)
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                used.setdefault(node.id, node.lineno)
            else:
                bound.add(node.id)
    return bound, used, star


def test_no_undefined_names():
    problems = []
    for dist in ("data", "compute", "ui"):
        for path in sorted((ROOT / dist / "src").rglob("*.py")):
            bound, used, star = _bound_and_used(ast.parse(path.read_text()))
            if star:
                continue
            for name, lineno in sorted(used.items(), key=lambda kv: kv[1]):
                if name in bound or name in BUILTINS or (name.startswith("__") and name.endswith("__")):
                    continue
                problems.append(f"{path.relative_to(ROOT)}:{lineno} {name}")
    assert not problems, "names used but never imported or defined:\n  " + "\n  ".join(problems)
