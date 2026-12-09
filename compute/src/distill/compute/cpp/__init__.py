"""distill.compute.cpp — optional compiled extension for high-performance telemetry.

Importing this package succeeds even when the C++ module has not been compiled.
Use ``distill.compute.cpp.is_available()`` to check at runtime.
"""
from __future__ import annotations
import logging

logger = logging.getLogger(__name__)


def is_available() -> bool:
    """Return True if the distill_cpp native extension is compiled and loadable."""
    try:
        import importlib
        importlib.import_module("distill_cpp")
        return True
    except ImportError as exc:
        logger.info("is_available: optional import unavailable: %s", exc)
        return False


def get_module():
    """Return the distill_cpp module, or None if not available."""
    try:
        import importlib
        return importlib.import_module("distill_cpp")
    except ImportError as exc:
        logger.info("get_module: optional import unavailable: %s", exc)
        return None
