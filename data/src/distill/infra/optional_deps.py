"""Probe for optional dependencies that may be missing or broken."""
from __future__ import annotations

import importlib
import logging

logger = logging.getLogger(__name__)


def module_available(name: str) -> bool:
    """True if `name` imports cleanly; a missing or broken package counts as unavailable."""
    try:
        importlib.import_module(name)
    except Exception as exc:
        absent = isinstance(exc, ModuleNotFoundError) and (exc.name or "").split(".")[0] == name.split(".")[0]
        if absent:
            logger.debug("optional module %s is not installed", name)
        else:
            logger.warning("optional module %s is installed but failed to import: %s: %s",
                           name, type(exc).__name__, exc)
        return False
    return True
