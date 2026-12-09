"""UI colours come from distill.ui.tokens: no hex or rgb()/rgba() literals anywhere else in ui/src."""
from __future__ import annotations

import ast
import re

from _sources import ROOT

UI = ROOT / "ui" / "src" / "distill" / "ui"
LITERAL = re.compile(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b|\brgba?\(\s*\d")


def _string_parts(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.lineno, node.value


def test_no_colour_literals_outside_tokens():
    offenders = []
    for path in sorted(UI.rglob("*.py")):
        if path.name == "tokens.py" or "__pycache__" in path.parts:
            continue
        for lineno, text in _string_parts(ast.parse(path.read_text())):
            if LITERAL.search(text):
                offenders.append(f"{path.relative_to(ROOT)}:{lineno}: {LITERAL.search(text).group(0)}")
    assert not offenders, "colour literals; use distill.ui.tokens:\n" + "\n".join(offenders)


def test_rgba_helper_matches_token():
    from distill.ui.tokens import COLOR_SUCCESS, rgba
    assert rgba(COLOR_SUCCESS, 0.15) == "rgba(34,197,94,0.15)"
