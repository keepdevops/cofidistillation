"""Scope-aware undefined-name check.

test_undefined_names.py counts a name as bound if it is imported or assigned anywhere in the
file, so it misses a name that is only bound inside a *different* function (an import local to
parse_args() used by main(), which crashed ``eval.quality`` at runtime). This check uses
``symtable``: a name a function reads without binding it must exist at module level or be a
builtin.
"""
from __future__ import annotations

import builtins
import symtable

from _sources import ROOT, source_files

BUILTINS = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__path__", "__class__", "__spec__"}


def scope_problems(source: str, filename: str = "<src>") -> list[tuple[str, str]]:
    """(function name, name) for every global a function reads that the module never binds."""
    top = symtable.symtable(source, filename, "exec")
    module_names = {
        s.get_name() for s in top.get_symbols()
        if s.is_assigned() or s.is_imported() or s.is_namespace() or s.is_parameter()
    }
    problems: list[tuple[str, str]] = []

    def walk(table: symtable.SymbolTable) -> None:
        for sym in table.get_symbols():
            name = sym.get_name()
            if sym.is_referenced() and sym.is_global() and name not in module_names and name not in BUILTINS:
                problems.append((table.get_name(), name))
        for child in table.get_children():
            walk(child)

    for child in top.get_children():
        walk(child)
    return problems


def test_no_scope_leaks():
    problems = []
    for _, path in source_files():
        source = path.read_text()
        if any(line.strip().startswith("from ") and line.strip().endswith("import *") for line in source.splitlines()):
            continue
        for func, name in sorted(set(scope_problems(source, str(path)))):
            problems.append(f"{path.relative_to(ROOT)}: {func}() uses {name!r}, which is not bound at module level")
    assert not problems, "names read in a function but bound only elsewhere:\n  " + "\n  ".join(problems)


def test_scope_check_catches_an_import_local_to_another_function():
    """The eval.quality bug: parse_args() imports a helper that main() calls."""
    src = (
        "def parse_args():\n"
        "    from os.path import join\n"
        "    return join('a', 'b')\n"
        "def main():\n"
        "    return join('a', 'b')\n"
    )
    assert scope_problems(src) == [("main", "join")]


def test_scope_check_accepts_module_level_and_local_names():
    src = (
        "import os\n"
        "def f(x):\n"
        "    y = os.sep\n"
        "    def g():\n"
        "        return x, y, len([])\n"
        "    return g\n"
    )
    assert scope_problems(src) == []
