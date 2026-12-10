"""Training curve plotting utilities for the distillation dashboard."""
from __future__ import annotations

from pathlib import Path

from .plot_training import DASHBOARD_STYLE, LOSS_PANEL, STATE_STYLE, build_training_figure, extract_series

def plot_from_state(state, title="Training"):
    if not state or not state.get("log_history"):
        return None
    series = extract_series(state["log_history"])
    return build_training_figure(series, title, STATE_STYLE,
                                 panels=[LOSS_PANEL, ("lr", STATE_STYLE.lr_label)])


def on_run_select(run_path):
    if not run_path:
        return None
    from .plot_training import load_metrics
    rows = load_metrics(run_path)
    if not rows:
        return None
    return build_training_figure(extract_series(rows), Path(run_path).name, DASHBOARD_STYLE)
