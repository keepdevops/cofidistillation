"""Warn the first time a recurring failure happens, then drop to debug.

For handlers in polling loops and retries, where a warning on every pass would flood the log.
"""
from __future__ import annotations

import logging
import threading

_seen: set[str] = set()
_lock = threading.Lock()


def warn_once(logger: logging.Logger, key: str, msg: str, *args: object) -> None:
    with _lock:
        first = key not in _seen
        _seen.add(key)
    if first:
        logger.warning(msg + " (further occurrences logged at debug)", *args)
    else:
        logger.debug(msg, *args)
