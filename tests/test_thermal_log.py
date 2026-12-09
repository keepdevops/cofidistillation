"""Thermal log reader (dashboard) and warn_once.

Run with: python -m pytest tests/test_thermal_log.py -v
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distill.infra.log_once import warn_once  # noqa: E402
from distill.ui import dashboard_thermal_log as tl  # noqa: E402

HEADER = "time                   CPU°C   GPU°C   SOC°C   CPU(W)  GPU(W)  Total(W)"


def test_table_columns_come_from_the_header_not_from_position():
    text = "time                 GPU°C  CPU°C  SOC°C  Total(W) CPU(W) GPU(W)\n---\n2026-12-09 10:00:00  30.0  40.0  50.0  9.0  1.0  2.0\n"
    (row,) = tl._parse_table(text)
    assert (row["cpu_temp_c"], row["gpu_temp_c"], row["total_power_w"]) == ("40.0", "30.0", "9.0")


def test_extra_columns_are_ignored_and_repeated_headers_are_accepted():
    text = f"{HEADER}  RAM\n---\n2026-12-09 10:00:00  40  39  41  1  2  3  12GB\n{HEADER}\n---\n2026-12-09 10:00:03  41  39  41  1  2  3\n"
    rows = tl._parse_table(text)
    assert [r["cpu_temp_c"] for r in rows] == ["40", "41"]


def test_header_missing_a_column_warns(caplog):
    with caplog.at_level(logging.WARNING, logger=tl.logger.name):
        tl._parse_table("time  CPU°C  GPU°C\n2026-12-09 10:00:00  40  39\n")
    assert "lacks columns" in caplog.text


def test_many_bad_cells_produce_two_warnings_not_one_per_cell(caplog):
    rows = [{"time": f"2026-12-09 10:00:{i:02d}", "cpu_temp_c": "N/A", "gpu_temp_c": "1",
             "soc_temp_c": "1", "cpu_power_w": "", "gpu_power_w": "1", "total_power_w": "1"} for i in range(30)]
    with caplog.at_level(logging.WARNING, logger=tl.logger.name):
        tl._parse_series(rows, True)
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 2


def test_warn_once_warns_first_then_debugs(caplog):
    log = logging.getLogger("t.warn_once")
    with caplog.at_level(logging.DEBUG, logger="t.warn_once"):
        for _ in range(3):
            warn_once(log, "test.key.unique", "boom %d", 1)
    assert [r.levelno for r in caplog.records] == [logging.WARNING, logging.DEBUG, logging.DEBUG]


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
