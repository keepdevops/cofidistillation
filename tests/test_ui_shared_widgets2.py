"""Launcher buttons, export widgets, dashboard run-dir dropdown and a few strings are each defined once."""
from __future__ import annotations

import ast

from distill.infra.paths import project_dir
from distill.ui.components import lora_config
from distill.ui.dashboard_widgets import run_dir_dropdown
from distill.ui.launch.tabs.widgets import refresh_button, status_box, stop_button
from distill.ui.tabs.export_widgets import path_choices_update, target_formats_checkbox

UI = project_dir() / "ui" / "src" / "distill" / "ui"


def _gr_calls(path, ctor, first_arg=None):
    out = []
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == ctor and getattr(n.func.value, "id", "") == "gr":
            if first_arg is None or (n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == first_arg):
                out.append((path.name, n.lineno))
    return out


def _all(ctor, first_arg=None, skip=()):
    return [c for p in UI.rglob("*.py") if p.name not in skip for c in _gr_calls(p, ctor, first_arg)]


def test_launcher_widgets():
    b = refresh_button(); s = stop_button(); st = status_box()
    assert (b.value, b.size, b.scale) == ("Refresh", "sm", 1)
    assert (s.value, s.variant, s.scale) == ("Stop", "stop", 1)
    assert (st.value, st.label, st.interactive) == ("idle", "Status", False)


def test_launcher_tabs_use_the_widgets():
    tabs = {p.name for p in (UI / "launch" / "tabs").glob("tab_*.py")}
    assert not [c for c in _all("Button", "Refresh") if c[0] in tabs]
    assert not [c for c in _all("Button", "Stop") if c[0] in tabs]


def test_export_widgets():
    cb = target_formats_checkbox()
    assert cb.label == "Target Formats" and cb.value == list(cb.value) and len(cb.choices) == 9
    assert path_choices_update(["/a", "/b"])["value"] == "/a" and path_choices_update([])["value"] == ""
    assert not [c for c in _all("CheckboxGroup") if c[0] in ("swarm_export.py", "quantize_export.py")]


def test_run_dir_dropdown():
    d = run_dir_dropdown(["/r/a", "/r/b"], scale=4)
    assert d.label == "Run directory" and d.value == "/r/a" and d.scale == 4
    assert run_dir_dropdown([]).value is None


def test_run_directory_label_is_spelled_once():
    hits = [(p.name, n.lineno) for p in UI.glob("dashboard*.py") if p.name != "dashboard_widgets.py"
            for n in ast.walk(ast.parse(p.read_text())) if isinstance(n, ast.Constant) and n.value == "Run directory"]
    assert not hits, hits


def test_strings_defined_once():
    ev = (UI / "dashboard_eval_ui.py").read_text()
    assert ev.count('"(no models found)"') == 1 and ev.count('"Load a model first."') == 1


def test_lora_fallback_dims_come_from_the_table():
    tree = ast.parse((UI / "components" / "lora_config.py").read_text())
    pairs = [n for n in ast.walk(tree) if isinstance(n, ast.Tuple) and [getattr(e, "value", None) for e in n.elts] == [2048, 24]]
    assert len(pairs) == 1, [n.lineno for n in pairs]   # the "1b" table entry only
