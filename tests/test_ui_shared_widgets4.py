"""Configure/eval/status widgets, the refresh button, the loss panel and two string groups are defined once."""
from __future__ import annotations

import ast

import gradio as gr

from distill.infra.config import cfg
from distill.infra.paths import project_dir
from distill.ui import dashboard_widgets, plot_training
from distill.ui.components import lora_metrics_charts
from distill.ui.launch.tabs import widgets
from distill.ui.tabs import alignment

UI = project_dir() / "ui" / "src" / "distill" / "ui"


def _calls(attr):
    for p in UI.rglob("*.py"):
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == attr:
                yield p, n


def _has_label(n, label):
    return any(k.arg == "label" and getattr(k.value, "value", None) == label for k in n.keywords)


def _strings(path):
    return [n.value for n in ast.walk(ast.parse((UI / path).read_text())) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def test_widget_values():
    t = cfg.training
    with gr.Blocks():
        assert widgets.kd_temperature_slider(t).value == t.kd_temperature
        assert widgets.learning_rate_number(t).value == t.learning_rate
        assert widgets.eval_batch_slider().value == cfg.eval.batch_size
        box = widgets.run_status_box()
        assert (box.label, box.value, box.interactive) == ("Run status", "idle", False)
        assert widgets.status_box().label == "Status"
        assert dashboard_widgets.load_refresh_button().value == "Load / Refresh"


def test_no_inline_copies_of_the_shared_widgets():
    # Other sliders share these labels but have their own ranges and defaults, so match on the default too.
    rules = (("Slider", "KD temperature", "attr='kd_temperature'"), ("Slider", "Batch size", "attr='eval'"),
             ("Number", "Learning rate", "attr='learning_rate'"), ("Textbox", "Run status", ""))
    offenders = [f"{p.name}:{n.lineno} {label}" for attr, label, marker in rules for p, n in _calls(attr)
                 if p.name != "widgets.py" and _has_label(n, label) and marker in ast.dump(n)
                 and (label != "Batch size" or "args=[Constant(value=1), Constant(value=32)]" in ast.dump(n))]
    offenders += [f"{p.name}:{n.lineno} refresh" for p, n in _calls("Button")
                  if getattr(n.args[0], "value", None) == "Load / Refresh" and p.name not in ("dashboard_widgets.py", "dashboard_thermal.py")]
    assert not offenders, offenders


def test_loss_panel_defined_once():
    assert plot_training.LOSS_PANEL == ("loss", "Loss")
    hits = [f"{p.name}:{n.lineno}" for p in UI.rglob("*.py") for n in ast.walk(ast.parse(p.read_text()))
            if isinstance(n, ast.Tuple) and [getattr(e, "value", None) for e in n.elts] == ["loss", "Loss"]]
    assert len(hits) == 1 and hits[0].startswith("plot_training.py"), hits


def test_alignment_sources_and_chart_title_spelled_once():
    assert (alignment.SOURCE_FLYWHEEL, alignment.SOURCE_UPLOAD, alignment.SOURCE_HF) == ("Flywheel (captured errors)", "Upload JSONL", "HF Dataset ID")
    s = _strings("tabs/alignment.py")
    assert s.count("Flywheel (captured errors)") == 1 and s.count("Upload JSONL") == 1
    assert lora_metrics_charts.ADAPTER_NORM_TITLE == "Adapter Norm"
    assert _strings("components/lora_metrics_charts.py").count("Adapter Norm") == 1
