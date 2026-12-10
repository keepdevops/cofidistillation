"""Repository and package directory helpers (no sys.path hacks).

`distill` is a PEP 420 namespace shared by distill-data, distill-compute and
distill-ui, so the repository root can no longer be derived by counting
`.parent`s from a module: every module goes through `project_dir()`.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

_ROOT_MARKER = "pixi.toml"


def package_dir() -> Path:
    """The `distill/` namespace directory of the distill-data distribution."""
    return Path(__file__).resolve().parent.parent


@lru_cache(maxsize=1)
def project_dir() -> Path:
    """Repository root: $DISTILL_ROOT, else the nearest ancestor holding pixi.toml.

    Falls back to the current directory (with a warning) when neither exists,
    e.g. in a non-editable install.
    """
    env = os.environ.get("DISTILL_ROOT")
    if env:
        return Path(env).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / _ROOT_MARKER).is_file():
            return parent
    logger.warning("No %s above %s and DISTILL_ROOT is unset; using the current directory",
                   _ROOT_MARKER, __file__)
    return Path.cwd()


def scripts_dir() -> Path:
    """`scripts/` dir (shell helpers, LaunchAgent assets, etc.)."""
    return project_dir() / "scripts"


def hf_home() -> Path:
    """The Hugging Face cache root: $HF_HOME, else ~/.cache/huggingface."""
    return Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
