#!/usr/bin/env python3
"""
Plot training curves from HuggingFace Trainer output.
Reads trainer_state.json and metrics.jsonl from output_dir.
Generates a dynamic 2–4-panel figure: loss, perplexity, grad norm, LR.
"""

import argparse
import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..infra.metrics_io import load_metrics
from distill.compute.export.plot_helpers import no_data_text
from distill.infra.artifacts import OUT_TORCH_DIR
from distill.infra.logging_setup import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


def extract_series(rows):
    """
    Extract named series from merged metric rows.
    Returns a dict of series name → (x_list, y_list).
    """
    train_steps, train_loss = [], []
    eval_steps, eval_loss = [], []
    grad_steps, grad_norm = [], []
    lr_by_step = {}

    for entry in rows:
        step = entry.get("step")
        if step is None:
            continue
        if "loss" in entry:
            train_steps.append(step)
            train_loss.append(entry["loss"])
        if "eval_loss" in entry:
            eval_steps.append(step)
            eval_loss.append(entry["eval_loss"])
        if "grad_norm" in entry:
            grad_steps.append(step)
            grad_norm.append(entry["grad_norm"])
        if "learning_rate" in entry:
            lr_by_step[step] = entry["learning_rate"]

    lr_steps = sorted(lr_by_step)
    lr_vals = [lr_by_step[s] for s in lr_steps]

    perp_steps = eval_steps[:]
    perp_vals = [math.exp(min(v, 20)) for v in eval_loss]

    return {
        "train_loss": (train_steps, train_loss),
        "eval_loss": (eval_steps, eval_loss),
        "perplexity": (perp_steps, perp_vals),
        "grad_norm": (grad_steps, grad_norm),
        "lr": (lr_steps, lr_vals),
    }


@dataclass(frozen=True)
class FigureStyle:
    """How one caller wants the shared training figure drawn."""
    width: float = 10
    height: float | None = None          # default: 3 per panel
    marker: float = 4
    legend_fontsize: float | None = None
    title_size: float = 12
    lr_label: str = "Learning Rate"
    empty_note: bool = True              # write "no data" in an empty panel
    draw_empty: bool = False             # always draw the train line and the legend, even with no points


CLI_STYLE = FigureStyle()
DASHBOARD_STYLE = FigureStyle(width=8, marker=3, legend_fontsize=8, title_size=11, empty_note=False)
STATE_STYLE = FigureStyle(width=8, height=5, marker=3, legend_fontsize=8, title_size=11,
                          lr_label="Learning rate", empty_note=False, draw_empty=True)


# (series key, axis title) of the loss panel every training chart starts with.
LOSS_PANEL = ("loss", "Loss")


def default_panels(series, lr_label="Learning Rate"):
    """Loss, then perplexity and grad norm when the run has them, then the learning rate."""
    panels = [LOSS_PANEL]
    if series["perplexity"][0]:
        panels.append(("perplexity", "Perplexity"))
    if series["grad_norm"][0]:
        panels.append(("grad_norm", "Grad Norm"))
    panels.append(("lr", lr_label))
    return panels


def build_training_figure(series, title, style=CLI_STYLE, panels=None):
    """One figure with a stacked panel per curve; ``series`` comes from ``extract_series``."""
    panels = panels or default_panels(series, style.lr_label)
    n = len(panels)
    fig, axes = plt.subplots(n, 1, figsize=(style.width, style.height or 3 * n), sharex=True)
    if n == 1:
        axes = [axes]
    fig.suptitle(title, fontsize=style.title_size)
    legend_kw = {"fontsize": style.legend_fontsize} if style.legend_fontsize else {}

    def draw(ax, xs, ys, *args, **kw):
        if xs or style.draw_empty:
            ax.plot(xs, ys, *args, **kw)
        elif style.empty_note:
            no_data_text(ax)

    for ax, (panel_id, ylabel) in zip(axes, panels):
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        if panel_id == "loss":
            t_steps, t_loss = series["train_loss"]
            e_steps, e_loss = series["eval_loss"]
            if t_steps or style.draw_empty:
                ax.plot(t_steps, t_loss, "b-", alpha=0.7, label="train loss")
            if e_steps:
                ax.plot(e_steps, e_loss, "g-o", markersize=style.marker, label="eval loss")
            if t_steps or e_steps or style.draw_empty:
                ax.legend(loc="upper right", **legend_kw)
            elif style.empty_note:
                no_data_text(ax)
        elif panel_id == "perplexity":
            draw(ax, *series["perplexity"], "m-o", markersize=style.marker)
        elif panel_id == "grad_norm":
            draw(ax, *series["grad_norm"], "r-", alpha=0.7)
        elif panel_id == "lr":
            lr_steps, lr_vals = series["lr"]
            if lr_steps:
                ax.plot(lr_steps, lr_vals, color="orange", alpha=0.8)
            elif style.empty_note:
                no_data_text(ax)
    axes[-1].set_xlabel("Step")
    plt.tight_layout()
    return fig


def plot_training(output_dir, out_file=None, title=None):
    rows = load_metrics(output_dir)
    if not rows:
        raise ValueError(f"No metrics found in {output_dir}")

    series = extract_series(rows)
    output_dir = Path(output_dir)
    run_name = output_dir.name or "training"
    build_training_figure(series, title or f"Training: {run_name}", CLI_STYLE)

    out_path = out_file or output_dir / "training_curves.png"
    try:
        plt.savefig(out_path, dpi=120)
    except OSError as e:
        logger.error("Failed to save plot to %s: %s", out_path, e)
        raise
    plt.close()
    return str(out_path)


def main():
    p = argparse.ArgumentParser(description="Plot training curves from distill output")
    p.add_argument("output_dir", type=str, nargs="?", default=f"./{OUT_TORCH_DIR}",
                   help="Path to training output (contains trainer_state.json)")
    p.add_argument("--out", "-o", type=str, default=None, help="Output image path")
    p.add_argument("--title", type=str, default=None)
    args = p.parse_args()
    try:
        out_path = plot_training(args.output_dir, args.out, args.title)
        logger.info("Saved plot to %s", out_path)
    except (FileNotFoundError, ValueError) as e:
        logger.error("Validation failed: %s", e)
        raise SystemExit(1)
    except (json.JSONDecodeError, OSError) as e:
        logger.error("I/O error: %s", e)
        raise SystemExit(1)
    except Exception as e:
        logger.exception("Unexpected error: %s", e)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
