"""Regex parsing, metrics extraction, progress bar HTML for the launch UI runner."""
from __future__ import annotations

import logging
import re

import pandas as pd

from distill.compute.orchestration.subprocess_runner import parse_log_line

from distill.ui.progress import parse_progress_from_log, progress_bar_html  # noqa: F401  (re-exported for launch.runner)

logger = logging.getLogger(__name__)



def extract_metrics_from_lines(lines: list[str], loss_step_counter: int) -> tuple[list[dict], int]:
    """Parse loss/grad_norm from trainer log lines. Returns (metrics_list, updated_counter)."""
    results = []
    for line in lines:
        if "eval_loss" in line and "loss=" not in line.replace("eval_loss", ""):
            continue

        loss_m = re.search(r"(?<!['\"\w])loss=([\d.eE+\-]+)", line)
        if not loss_m:
            loss_m = re.search(r"['\"]loss['\"]\s*:\s*['\"]?([\d.eE+\-]+)['\"]?", line)
        if not loss_m:
            continue
        try:
            loss = float(loss_m.group(1))
        except ValueError as exc:
            logger.warning("extract_metrics_from_lines: %s: %s", type(exc).__name__, exc)
            continue

        loss_step_counter += 1
        step_m = re.search(r"(?<!['\"\w])step=(\d+)", line) or \
                 re.search(r"['\"]step['\"]\s*:\s*(\d+)", line)
        epoch_m = re.search(r"(?<!['\"\w])epoch=([\d.]+)", line) or \
                  re.search(r"['\"]epoch['\"]\s*:\s*['\"]?([\d.]+)['\"]?", line)
        grad_m = re.search(r"['\"]grad_norm['\"]\s*:\s*['\"]?([\d.eE+\-]+)['\"]?", line)

        step = int(step_m.group(1)) if step_m else loss_step_counter
        entry: dict = {"step": step, "loss": loss}
        if epoch_m:
            entry["epoch"] = float(epoch_m.group(1))
        if grad_m:
            try:
                entry["grad_norm"] = float(grad_m.group(1))
            except ValueError as exc:
                logger.warning("extract_metrics_from_lines: %s: %s", type(exc).__name__, exc)
        results.append(entry)
    return results, loss_step_counter


def loss_plot_data(loss_history: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not loss_history:
        return pd.DataFrame({"step": [0], "loss": [0.0]}), pd.DataFrame({"step": [0], "grad_norm": [0.0]})
    loss_rows = [{"step": e["step"], "loss": e["loss"]} for e in loss_history]
    grad_rows = [{"step": e["step"], "grad_norm": e["grad_norm"]}
                 for e in loss_history if "grad_norm" in e]
    return pd.DataFrame(loss_rows), pd.DataFrame(grad_rows) if grad_rows else pd.DataFrame({"step": [], "grad_norm": []})


def parse_line_to_json(line: str) -> dict | None:
    """Extract structured metrics from a log line and keep the raw text as `msg`."""
    entry = parse_log_line(line)
    if entry is not None:
        entry["msg"] = line.strip()
    return entry
