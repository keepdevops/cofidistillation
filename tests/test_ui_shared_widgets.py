"""Quant choices, serve backends, shared data-tab widgets and two local constants are each defined once."""
from __future__ import annotations

import ast

from distill.compute.backend_choices import SERVE_BACKENDS
from distill.infra.paths import project_dir
from distill.ui.launch.tabs.widgets import magpie_backend_radio, offline_checkbox
from distill.ui.tabs.experiments import EMPTY_HEADERS, _load_runs
from distill.ui.tabs.swarm_utils import QUANT_METHOD_CHOICES

ROOT = project_dir()
UI = ROOT / "ui" / "src" / "distill" / "ui"
SOURCES = [p for pkg in ("compute", "ui") for p in (ROOT / pkg / "src").rglob("*.py")]


def _lists(path):
    return [n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.List)
            and n.elts and all(isinstance(e, ast.Constant) for e in n.elts)]


def _spelled(values, allowed):
    return [f"{p.relative_to(ROOT)}:{n.lineno}" for p in SOURCES if p.name not in allowed
            for n in _lists(p) if [e.value for e in n.elts] == values]


def test_quant_and_serve_lists_are_not_repeated():
    assert not _spelled(QUANT_METHOD_CHOICES, {"swarm_utils.py"})
    assert not _spelled(SERVE_BACKENDS, {"backend_choices.py"})


def test_data_tab_widgets():
    radio, box = magpie_backend_radio(), offline_checkbox()
    assert radio.value == "auto" and [c[0] for c in radio.choices] == ["auto", "mlx", "mps"]
    assert box.value is False and box.label == "Offline (use cached model)"


def test_tabs_do_not_rebuild_the_shared_widgets():
    offenders = []
    for name in ("tab_data_prep.py", "tab_domain.py"):
        for n in ast.walk(ast.parse((UI / "launch" / "tabs" / name).read_text())):
            if isinstance(n, ast.Constant) and n.value in ("Offline (use cached model)", "auto picks MLX on Apple Silicon (2-4× faster than MPS)"):
                offenders.append(f"{name}:{n.lineno}")
    assert not offenders, offenders


def test_empty_experiment_headers_come_from_one_constant():
    assert len(EMPTY_HEADERS) == 6 and isinstance(_load_runs()[1], list)
    text = (UI / "tabs" / "experiments.py").read_text()
    assert text.count('"Run ID"') == 1


def test_no_model_message_is_defined_once():
    text = (UI / "dashboard_run_evals.py").read_text()
    assert text.count("No model path specified") == 1
