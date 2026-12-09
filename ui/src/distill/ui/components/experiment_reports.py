"""Experiment report generator — HTML export of run history.

Produces a self-contained HTML file with training curves, metric tables,
and config summaries for a given run or set of runs.
"""
from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import Any

from distill.ui.tokens import (
    COLOR_BG_PAGE, COLOR_CYAN_200, COLOR_ERROR, COLOR_INDIGO_200, COLOR_INDIGO_300, COLOR_PANEL,
    COLOR_PRIMARY, COLOR_SUCCESS, COLOR_SURFACE, COLOR_TEXT, COLOR_TEXT_MUTED, rgba,
)

logger = logging.getLogger(__name__)

_REPORT_CSS = f"""  body {{ font-family: 'Inter', sans-serif; background: {COLOR_BG_PAGE}; color: {COLOR_TEXT};
         max-width: 900px; margin: 2rem auto; padding: 0 1rem; }}
  h1 {{ color: {COLOR_INDIGO_300}; border-bottom: 1px solid {COLOR_PANEL}; padding-bottom: .5rem; }}
  h2 {{ color: {COLOR_INDIGO_200}; margin-top: 2rem; }}
  table {{ width: 100%; border-collapse: collapse; margin: 1rem 0; }}
  th {{ background: {COLOR_PANEL}; color: {COLOR_TEXT_MUTED}; font-size: .8rem;
        text-transform: uppercase; padding: .5rem; text-align: left; }}
  td {{ padding: .4rem .5rem; border-bottom: 1px solid {COLOR_PANEL}; font-size: .875rem; }}
  tr:hover td {{ background: {COLOR_PANEL}; }}
  .badge {{ display: inline-block; padding: .1rem .5rem; border-radius: 999px;
            font-size: .75rem; font-weight: 600; }}
  .ok   {{ background: {rgba(COLOR_SUCCESS, .15)}; color: {COLOR_SUCCESS}; }}
  .fail {{ background: {rgba(COLOR_ERROR, .15)};  color: {COLOR_ERROR}; }}
  pre  {{ background: {COLOR_SURFACE}; padding: 1rem; border-radius: .5rem;
          font-size: .8rem; overflow-x: auto; color: {COLOR_CYAN_200}; }}
  .metric {{ display: inline-block; text-align: center; padding: .75rem 1rem;
             background: {COLOR_PANEL}; border-radius: .5rem; margin: .3rem; }}
  .mv  {{ font-size: 1.6rem; font-weight: 800; color: {COLOR_PRIMARY}; }}
  .ml  {{ font-size: .7rem; color: {COLOR_TEXT_MUTED}; text-transform: uppercase; }}"""


def _render(title: str, subtitle: str, content: str) -> str:
    """Return the full HTML report page."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Distillation Run Report — {title}</title>
<style>
{_REPORT_CSS}
</style>
</head>
<body>
<h1>🌭 Distillation Run Report</h1>
<p style="color:{COLOR_TEXT_MUTED}">{subtitle}</p>
{content}
</body>
</html>"""


def _metric_badge(k: str, v: Any) -> str:
    return f'<div class="metric"><div class="mv">{v}</div><div class="ml">{k}</div></div>'


def _table_from_dict(d: dict, title: str = "") -> str:
    rows = "".join(
        f"<tr><td><b>{k}</b></td><td>{v}</td></tr>"
        for k, v in d.items()
    )
    header = f"<h2>{title}</h2>" if title else ""
    return f"{header}<table><tr><th>Key</th><th>Value</th></tr>{rows}</table>"


def build_run_report(run: dict[str, Any]) -> str:
    """Return full HTML string for a single run dict."""
    cfg = run.get("config", {})
    metrics = run.get("metrics", {})
    ts = run.get("timestamp", "")
    run_id = run.get("run_id", "run")

    badge_keys = ["perplexity", "quality_score", "tokens_per_sec", "param_count"]
    badges = ""
    for k in badge_keys:
        v = metrics.get(k)
        if v is not None:
            label = k.replace("_", " ").title()
            fmt = f"{v:.2f}" if isinstance(v, float) else str(v)
            badges += _metric_badge(label, fmt)

    content = (
        f"<div>{badges}</div>"
        + _table_from_dict(cfg, "Configuration")
        + _table_from_dict(metrics, "Metrics")
    )

    log_tail = run.get("log_tail", [])
    if log_tail:
        log_html = "<pre>" + "\n".join(str(l) for l in log_tail[-30:]) + "</pre>"
        content += f"<h2>Log Tail</h2>{log_html}"

    return _render(
        title=run_id,
        subtitle=f"Run: {run_id} · {ts}",
        content=content,
    )


def export_run_to_file(run: dict[str, Any]) -> str:
    """Write a run report to a temp HTML file and return the path."""
    html = build_run_report(run)
    run_id = run.get("run_id", "run").replace("/", "_")
    tmp = tempfile.NamedTemporaryFile(
        suffix=f"_{run_id}.html", prefix="distill_report_",
        delete=False, mode="w", encoding="utf-8",
    )
    tmp.write(html)
    tmp.close()
    logger.info("Report written to %s", tmp.name)
    return tmp.name


def export_all_runs(experiment_log_path: str | None = None) -> str:
    """Export all runs in the log to a single HTML file."""
    try:
        from distill.data.experiments.experiment_log import ExperimentLog
        log = ExperimentLog(experiment_log_path or "experiment_log.jsonl")
        runs = log.load_all()
    except Exception as exc:
        logger.error("export_all_runs: %s", exc)
        return ""

    if not runs:
        return ""

    sections = "".join(build_run_report(r) for r in runs[-50:])
    html = _render(
        title="All Runs",
        subtitle=f"{len(runs)} runs exported",
        content=sections,
    )
    tmp = tempfile.NamedTemporaryFile(
        suffix="_all_runs.html", prefix="distill_report_",
        delete=False, mode="w", encoding="utf-8",
    )
    tmp.write(html)
    tmp.close()
    return tmp.name
