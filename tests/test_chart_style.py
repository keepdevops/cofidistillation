"""The dark Plotly look is defined once, in ui/chart_style.py."""
from __future__ import annotations

import ast

from distill.infra.paths import project_dir
from distill.ui.chart_style import PLOTLY_TEMPLATE, dark_layout
from distill.ui.tokens import COLOR_SURFACE, COLOR_TEXT

UI = project_dir() / "ui" / "src" / "distill" / "ui"
OWN_KEYS = {"paper_bgcolor", "plot_bgcolor", "template"}


def test_dark_layout_shape():
    assert dark_layout() == {
        "template": PLOTLY_TEMPLATE, "paper_bgcolor": COLOR_SURFACE, "plot_bgcolor": COLOR_SURFACE,
        "font": {"color": COLOR_TEXT},
    }
    assert dark_layout(11, height=5)["font"] == {"color": COLOR_TEXT, "size": 11}
    assert dark_layout(height=5)["height"] == 5


def test_charts_do_not_spell_out_the_dark_look():
    offenders = []
    for f in UI.rglob("*.py"):
        if f.name == "chart_style.py":
            continue
        for n in ast.walk(ast.parse(f.read_text())):
            if isinstance(n, ast.keyword) and n.arg in OWN_KEYS:
                offenders.append(f"{f.relative_to(UI)}:{n.value.lineno} {n.arg}=")
    assert not offenders, "use dark_layout():\n  " + "\n  ".join(offenders)
