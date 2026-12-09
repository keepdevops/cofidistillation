"""Every `except` in the three packages must log or re-raise.

A handler that only passes, returns or continues hides the failure from everyone,
including whoever is debugging it later. Add `logger.warning(...)` (or `.exception`)
or re-raise.
Run with: python -m pytest tests/test_no_silent_failures.py -v
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

LOG_METHODS = {"debug", "info", "warning", "warn", "error", "exception", "critical", "log"}


def _handled(handler: ast.ExceptHandler) -> bool:
    for node in ast.walk(handler):
        if isinstance(node, ast.Raise):
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in LOG_METHODS:
                return True
    return False


def _silent_handlers() -> list[str]:
    found = []
    for pkg in ("data", "compute", "ui"):
        for path in sorted((ROOT / pkg / "src").rglob("*.py")):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.ExceptHandler) and not _handled(node):
                    found.append(f"{path.relative_to(ROOT)}:{node.lineno}")
                if isinstance(node, ast.With):
                    for item in node.items:
                        call = item.context_expr
                        if isinstance(call, ast.Call) and ast.unparse(call.func).endswith("suppress"):
                            found.append(f"{path.relative_to(ROOT)}:{node.lineno} (suppress)")
    return found


def test_no_handler_swallows_errors_silently():
    silent = _silent_handlers()
    assert not silent, "except blocks that neither log nor re-raise:\n  " + "\n  ".join(silent)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
