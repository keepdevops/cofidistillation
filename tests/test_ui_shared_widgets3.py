"""Server arguments, buttons, shared widgets, the algorithm panel, domain ids and chart helpers are defined once."""
from __future__ import annotations

import argparse
import ast

import gradio as gr

from distill.infra.config import cfg
from distill.infra.paths import project_dir
from distill.ui import button_widgets
from distill.ui.eval.gradio_ui_widgets import model_dir_textbox
from distill.ui.launch.runner_launch import normalize_domain_id
from distill.ui.launch.tabs import widgets
from distill.ui.server_args import add_server_args

UI = project_dir() / "ui" / "src" / "distill" / "ui"


def _calls():
    for p in UI.rglob("*.py"):
        src = p.read_text()
        for n in ast.walk(ast.parse(src)):
            if isinstance(n, ast.Call):
                yield p, n, src


def _first_arg(n):
    return getattr(n.args[0], "value", None) if n.args else None


def test_server_args_defaults():
    ns = argparse.ArgumentParser()
    add_server_args(ns)
    got = ns.parse_args([])
    assert (got.port, got.host) == (cfg.services.gradio_port, cfg.services.ui_host)
    ns = argparse.ArgumentParser()
    add_server_args(ns, host=False)
    assert not hasattr(ns.parse_args([]), "host")


def test_port_and_host_flags_only_in_server_args():
    offenders = [f"{p.name}:{n.lineno}" for p, n, _ in _calls() if getattr(n.func, "attr", "") == "add_argument"
                 and _first_arg(n) in ("--port", "--host") and p.name != "server_args.py"]
    assert not offenders, offenders


def test_domain_id_normalisation():
    assert normalize_domain_id(None) == "" and normalize_domain_id(" My Domain ") == "my_domain"
    offenders = [f"{p.name}:{n.lineno}" for p, n, _ in _calls() if getattr(n.func, "attr", "") == "replace"
                 and _first_arg(n) == " " and p.name != "runner_launch.py"]
    assert not offenders, offenders


def test_buttons_are_built_once():
    with gr.Blocks():
        assert button_widgets.scan_button().value == "🔍 Scan"
        cancel = button_widgets.cancel_button()
        assert (cancel.value, cancel.interactive, cancel.variant) == ("⏹ Cancel", False, "stop")
        assert button_widgets.reload_button().value == "↻ Refresh"
    offenders = [f"{p.name}:{n.lineno}" for p, n, _ in _calls() if getattr(n.func, "attr", "") == "Button"
                 and _first_arg(n) in ("🔍 Scan", "⏹ Cancel", "↻ Refresh") and p.name != "button_widgets.py"]
    assert not offenders, offenders


def test_shared_widgets():
    with gr.Blocks():
        assert model_dir_textbox("/m").value == "/m"
        assert widgets.plain_offline_checkbox().label == "Offline"
        assert widgets.offline_checkbox().label == "Offline (use cached model)"
        assert widgets.min_response_words_slider().value == cfg.filter.min_response_words
    offenders = [f"{p.name}:{n.lineno}" for p, n, _ in _calls() if p.name not in ("widgets.py", "gradio_ui_widgets.py")
                 and ((getattr(n.func, "attr", "") == "Textbox" and any(getattr(k.value, "value", None) == "Model directory" for k in n.keywords))
                 or (getattr(n.func, "attr", "") == "Slider" and any(getattr(k.value, "value", None) == "Min response words" for k in n.keywords))
                 or (getattr(n.func, "attr", "") == "Checkbox" and any(getattr(k.value, "value", None) == "Offline" for k in n.keywords)))]
    assert not offenders, offenders


def test_algorithm_reference_built_once():
    offenders = [f"{p.name}:{n.lineno}" for p, n, _ in _calls() if getattr(n.func, "attr", "") == "Markdown"
                 and "Algorithm Reference" in str(_first_arg(n)) and p.name != "algorithm_reference.py"]
    assert not offenders, offenders


def test_chart_helpers_are_used():
    for rel, needle in (("dashboard_experiments.py", "set_xticklabels"), ("components/lora_metrics_charts.py", "Waiting for LoRA metrics")):
        assert (UI / rel).read_text().count(needle) == 1, rel
