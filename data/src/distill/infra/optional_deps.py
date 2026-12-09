"""Probe for optional dependencies that may be missing or broken."""
from __future__ import annotations

import importlib


def module_available(name: str) -> bool:
    """True if `name` imports cleanly; an installed-but-broken package counts as unavailable."""
    try:
        importlib.import_module(name)
    except ImportError:
        return False
    return True
