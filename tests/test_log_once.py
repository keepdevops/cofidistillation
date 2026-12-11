"""warn_once: the first call warns, repeats drop to debug."""
from __future__ import annotations

import logging

from distill.infra.log_once import warn_once


def test_warn_once_warns_first_then_debugs(caplog):
    log = logging.getLogger("t.warn_once")
    with caplog.at_level(logging.DEBUG, logger="t.warn_once"):
        for _ in range(3):
            warn_once(log, "test.key.unique", "boom %d", 1)
    assert [r.levelno for r in caplog.records] == [logging.WARNING, logging.DEBUG, logging.DEBUG]
