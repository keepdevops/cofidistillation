"""Every `except` in the three packages must log at warning level or above, or re-raise.

A handler that only passes, returns or continues hides the failure from everyone,
including whoever is debugging it later; a debug or info line is invisible at the
default log level. Two kinds of handler are not failures and are treated differently:
a missing optional dependency (`ImportError`, `ModuleNotFoundError`) and Ctrl-C
(`KeyboardInterrupt`) may log at any level, and `queue.Empty` ends a non-blocking drain and needs no log at all. In polling loops use
`warn_once` (distill.infra.log_once): a warning the first time, debug afterwards.
Run with: python -m pytest tests/test_no_silent_failures.py -v
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

LOUD = {"warning", "warn", "error", "exception", "critical"}
ANY_LEVEL = LOUD | {"debug", "info"}
EXPECTED = {"ImportError", "ModuleNotFoundError", "KeyboardInterrupt"}


def _caught(handler: ast.ExceptHandler) -> set[str]:
    if handler.type is None:
        return {"BaseException"}
    return {ast.unparse(n) for n in ast.walk(handler.type) if isinstance(n, (ast.Name, ast.Attribute))}


def _handled(handler: ast.ExceptHandler) -> bool:
    caught = _caught(handler)
    if caught == {"queue.Empty", "queue"}:
        return True
    levels = ANY_LEVEL if caught & EXPECTED else LOUD
    for node in ast.walk(handler):
        if isinstance(node, ast.Raise):
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            receiver = ast.unparse(node.func.value).lower()
            if node.func.attr in levels and "log" in receiver:
                return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "warn_once":
            return True
    return False


def _suppress_names(tree: ast.AST) -> set[str]:
    names = {"suppress"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "contextlib":
            names |= {a.asname or a.name for a in node.names if a.name == "suppress"}
    return names


def _silent_handlers() -> list[str]:
    found = []
    for pkg in ("data", "compute", "ui"):
        for path in sorted((ROOT / pkg / "src").rglob("*.py")):
            tree = ast.parse(path.read_text())
            suppress = _suppress_names(tree)
            for node in ast.walk(tree):
                if isinstance(node, ast.ExceptHandler) and not _handled(node):
                    found.append(f"{path.relative_to(ROOT)}:{node.lineno}")
                if isinstance(node, ast.With):
                    for item in node.items:
                        call = item.context_expr
                        if isinstance(call, ast.Call) and ast.unparse(call.func).split(".")[-1] in suppress:
                            found.append(f"{path.relative_to(ROOT)}:{node.lineno} (suppress)")
    return found


def test_no_handler_swallows_errors_silently():
    silent = _silent_handlers()
    assert not silent, "except blocks that neither log nor re-raise:\n  " + "\n  ".join(silent)


def _handler(src: str) -> ast.ExceptHandler:
    return next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ExceptHandler))


def test_guard_rejects_quiet_handlers_and_accepts_loud_ones():
    assert not _handled(_handler("try:\n    x()\nexcept Exception:\n    pass"))
    assert not _handled(_handler("try:\n    x()\nexcept Exception:\n    logger.debug('x')"))
    assert not _handled(_handler("try:\n    x()\nexcept Exception:\n    other.info('x')"))
    assert _handled(_handler("try:\n    x()\nexcept Exception:\n    logger.warning('x')"))
    assert _handled(_handler("try:\n    x()\nexcept Exception:\n    raise"))
    assert _handled(_handler("try:\n    x()\nexcept ImportError:\n    logger.info('x')"))
    assert _handled(_handler("try:\n    x()\nexcept queue.Empty:\n    pass"))
    assert not _handled(_handler("try:\n    x()\nexcept Empty:\n    pass"))
    assert _handled(_handler("try:\n    x()\nexcept OSError:\n    warn_once(logger, 'k', 'x')"))


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
