"""One log format for every CLI and app entry point.

``setup_logging()`` configures the root logger the way the tools always did. Without ``datefmt`` the
timestamps carry milliseconds ("2026-12-09 20:21:58,975"); the training and monitoring tools pass
``LOG_DATE_FORMAT`` for whole seconds. Like ``logging.basicConfig`` it does nothing when the root
logger already has handlers.
"""
from __future__ import annotations

import logging

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(level: int = logging.INFO, datefmt: str | None = None) -> None:
    logging.basicConfig(level=level, format=LOG_FORMAT, datefmt=datefmt)
