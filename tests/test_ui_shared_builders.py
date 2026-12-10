"""Shared builders: data-tool argv, the training figure, and the live loss/grad charts."""
from __future__ import annotations

import ast
import sys

import matplotlib
import pytest

matplotlib.use("Agg")

from distill.infra.config import cfg
from distill.infra.paths import project_dir
from distill.ui import data_cmds as d
from distill.ui import plot_training as pt

PY = [sys.executable, "-m"]


def test_magpie_cmd_flags_and_filter_target():
    assert d.magpie_cmd(" out ") == [*PY, "distill.data.magpie", "--output_dir", "out"]
    cmd = d.magpie_cmd("out", teacher=" t/x ", domain="coding", n=5.0, batch_size=2, backend="mlx",
                       inst_temp=0.912345, resp_temp=0.7, use_filter=True, target=10, offline=True)
    assert cmd[3:] == ["--teacher", "t/x", "--domain", "coding", "--n", "5", "--output_dir", "out",
                       "--backend", "mlx", "--batch_size", "2", "--inst_temp", "0.9123",
                       "--resp_temp", "0.7", "--filter", "--target", "10", "--offline"]
    assert "--target" not in d.magpie_cmd("out", use_filter=False, target=10)
    assert "--target" not in d.magpie_cmd("out", use_filter=True, target=0)


def test_synth_cmd_open_wins_over_teacher():
    cmd = d.synth_cmd("t/x", True, "out", 10, 2, 0.9, 5)
    assert "--open" in cmd and "--teacher" not in cmd
    assert d.synth_cmd("t/x", False, "out", 10, 2, 0.9, 5)[-2:] == ["--teacher", "t/x"]


def test_filter_cmd():
    assert d.filter_cmd("ds", "out", 500, 30, 0.4, True)[-1] == "--offline"


def _series():
    rows = [{"step": i, "loss": 2.0 / i, "learning_rate": 1e-4, "grad_norm": 0.5} for i in range(1, 5)]
    rows.append({"step": 4, "eval_loss": 1.0})
    return pt.extract_series(rows)


@pytest.mark.parametrize("style,n_axes", [(pt.CLI_STYLE, 4), (pt.DASHBOARD_STYLE, 4)])
def test_figure_has_a_panel_per_available_curve(style, n_axes):
    fig = pt.build_training_figure(_series(), "T", style)
    assert [ax.get_ylabel() for ax in fig.axes] == ["Loss", "Perplexity", "Grad Norm", "Learning Rate"][:n_axes]


def test_figure_drops_panels_the_run_lacks_and_honours_the_style():
    s = pt.extract_series([{"step": 1, "loss": 1.0}, {"step": 2, "loss": 0.5}])
    fig = pt.build_training_figure(s, "T", pt.STATE_STYLE, panels=[("loss", "Loss"), ("lr", "Learning rate")])
    assert [ax.get_ylabel() for ax in fig.axes] == ["Loss", "Learning rate"]
    assert tuple(fig.get_size_inches()) == (8, 5)
    assert [ax.get_ylabel() for ax in pt.build_training_figure(s, "T").axes] == ["Loss", "Learning Rate"]


def test_live_loss_and_grad_plots():
    import gradio as gr
    from distill.ui.launch.tabs.live_plots import build_loss_grad_plots
    with gr.Blocks():
        loss, grad = build_loss_grad_plots()
    assert (loss.title, loss.y, grad.title, grad.y) == ("Training Loss", "loss", "Gradient Norm", "grad_norm")


def test_tabs_and_ui_do_not_rebuild_these_by_hand():
    root = project_dir() / "ui" / "src" / "distill" / "ui"
    offenders = []
    for path in root.rglob("*.py"):
        if path.name in ("data_cmds.py", "live_plots.py"):
            continue
        for n in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(n, ast.Constant) and n.value in ("distill.data.magpie", "distill.data.filter",
                                                          "distill.data.synth", "distill.magpie_synth",
                                                          "distill.filter_dataset", "distill.generate_synthetic_data"):
                offenders.append(f"{path.relative_to(root)}:{n.lineno} {n.value}")
    assert not offenders, "build data-tool commands with ui/data_cmds.py:\n  " + "\n  ".join(offenders)
