"""
Thermal log parsing and plot generation for the dashboard thermal tab.
"""
import csv
import logging
from datetime import datetime
from pathlib import Path

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


_HEADER_KEYS = {
    "CPU°C": "cpu_temp_c", "GPU°C": "gpu_temp_c", "SOC°C": "soc_temp_c",
    "CPU(W)": "cpu_power_w", "GPU(W)": "gpu_power_w", "Total(W)": "total_power_w",
}


def _parse_table(text: str):
    """Parse the fixed-width table `services.sh monitor` writes, naming columns from its header line(s)."""
    rows, columns = [], None
    for line in text.splitlines():
        parts = line.split()
        if parts[:1] == ["time"]:
            columns = [_HEADER_KEYS.get(name) for name in parts[1:]]
            missing = sorted(set(_HEADER_KEYS.values()) - set(columns))
            if missing:
                logger.warning("thermal table header lacks columns %s: %s", missing, line.strip())
        elif columns is not None and len(parts) > 2 and parts[0][:1].isdigit():
            row = {"time": f"{parts[0]} {parts[1]}"}
            row.update({key: val for key, val in zip(columns, parts[2:]) if key})
            rows.append(row)
    return rows


def _parse_csv_rows(p: Path):
    """Read rows from a thermal log (CSV from temp_logger, or the table from services.sh), return (rows, has_temp)."""
    rows = []
    try:
        with open(p, newline="") as f:
            text = f.read()
        if text.lstrip().startswith("time,"):
            rows = list(csv.DictReader(text.splitlines()))
        else:
            rows = _parse_table(text)
            if not rows and text.strip():
                logger.error("load_thermal: %s is neither CSV nor the services.sh table format", p)
    except OSError as exc:
        logger.error("load_thermal OSError reading %s: %s", p, exc)
        return [], False
    if not rows:
        return [], False
    has_temp = "cpu_temp_c" in list(rows[0].keys())
    return rows, has_temp


def _parse_series(rows, has_temp):
    """Convert CSV rows to time-series lists. Returns (times, cpu_t, gpu_t, soc_t, cpu_w, gpu_w, tot_w)."""
    bad_cells = []

    def _f(v):
        if v is None or str(v).strip() == "":
            return float("nan")
        try:
            return float(v)
        except (TypeError, ValueError) as exc:
            if not bad_cells:
                logger.warning("_parse_series: non-numeric value %r (%s); further ones are counted", v, type(exc).__name__)
            bad_cells.append(v)
            return float("nan")

    times, cpu_t, gpu_t, soc_t, cpu_w, gpu_w, tot_w = [], [], [], [], [], [], []
    skipped = 0
    for row in rows:
        try:
            t = datetime.strptime(row["time"].strip(), "%Y-%m-%d %H:%M:%S")
        except (ValueError, KeyError) as exc:
            if not skipped:
                logger.warning("_parse_series: bad time in row %r (%s); further ones are counted", row, type(exc).__name__)
            skipped += 1
            continue
        times.append(t)
        if has_temp:
            cpu_t.append(_f(row.get("cpu_temp_c", "")))
            gpu_t.append(_f(row.get("gpu_temp_c", "")))
            soc_t.append(_f(row.get("soc_temp_c", "")))
            cpu_w.append(_f(row.get("cpu_power_w", "")))
            gpu_w.append(_f(row.get("gpu_power_w", "")))
            tot_w.append(_f(row.get("total_power_w", "")))
    if skipped > 1:
        logger.warning("_parse_series: skipped %d of %d rows with a missing or malformed 'time'", skipped, len(rows))
    if len(bad_cells) > 1:
        logger.warning("_parse_series: %d non-numeric values were plotted as gaps", len(bad_cells))
    return times, cpu_t, gpu_t, soc_t, cpu_w, gpu_w, tot_w


def _render_figure(p: Path, has_temp, times, cpu_t, gpu_t, soc_t, cpu_w, gpu_w, tot_w):
    """Build and return a matplotlib figure from parsed thermal series."""
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    fig.suptitle(f"Thermal — {p.name}", fontsize=11)
    ax0, ax1 = axes
    if has_temp:
        ax0.plot(times, cpu_t, label="CPU", color="steelblue")
        ax0.plot(times, gpu_t, label="GPU", color="tomato")
        ax0.plot(times, soc_t, label="SOC", color="goldenrod", linestyle="--", alpha=0.6)
        ax0.axhline(90, color="red", linestyle=":", linewidth=1, label="pause threshold (90°C)")
    ax0.set_ylabel("°C")
    ax0.legend(loc="upper left", fontsize=8)
    ax0.grid(True, alpha=0.3)
    if has_temp:
        ax1.plot(times, cpu_w, label="CPU", color="steelblue")
        ax1.plot(times, gpu_w, label="GPU", color="tomato")
        ax1.plot(times, tot_w, label="Total", color="gray", linestyle="--", alpha=0.7)
    ax1.set_ylabel("W")
    ax1.set_xlabel("Time")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, alpha=0.3)
    fig.autofmt_xdate(rotation=30)
    plt.tight_layout()
    return fig


def _no_plot(message: str):
    logger.warning("load_thermal: %s", message)
    gr.Warning(message)
    return None


def load_thermal(log_path):
    """Parse a thermal log and return a matplotlib figure, or None (with a warning shown to the user)."""
    p = Path(log_path)
    if not p.exists():
        return _no_plot(f"Thermal log not found: {p}")
    rows, has_temp = _parse_csv_rows(p)
    if not rows:
        return _no_plot(f"No thermal readings in {p.name}")
    times, cpu_t, gpu_t, soc_t, cpu_w, gpu_w, tot_w = _parse_series(rows, has_temp)
    if not times:
        return _no_plot(f"No rows in {p.name} had a valid time")
    return _render_figure(p, has_temp, times, cpu_t, gpu_t, soc_t, cpu_w, gpu_w, tot_w)
