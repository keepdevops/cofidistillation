"""Repository and package directory helpers (no sys.path hacks).

`distill` is a PEP 420 namespace shared by distill-data, distill-compute and
distill-ui, so the repository root can no longer be derived by counting
`.parent`s from a module: every module goes through `project_dir()`.
"""

from __future__ import annotations

import logging
import os
import shutil
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

_ROOT_MARKER = "pixi.toml"


def remove_existing_quant_dir(path: Path) -> None:
    """Delete a previous quantised output folder so the new one starts clean."""
    if path.exists():
        logger.info("Removing existing quantized dir: %s", path)
        shutil.rmtree(path)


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


HF_HOME_VAR = "HF_HOME"
HF_DATASETS_CACHE_VAR = "HF_DATASETS_CACHE"


def hf_home() -> Path:
    """The Hugging Face cache root: $HF_HOME, else ~/.cache/huggingface."""
    return Path(os.environ.get(HF_HOME_VAR) or Path.home() / ".cache" / "huggingface")


def set_hf_cache_env(hf_home_dir: str | Path | None = None, datasets_cache: str | Path | None = None) -> None:
    """Point the Hugging Face libraries at these folders (whichever are given) for this process."""
    if hf_home_dir is not None:
        os.environ[HF_HOME_VAR] = str(hf_home_dir)
    if datasets_cache is not None:
        os.environ[HF_DATASETS_CACHE_VAR] = str(datasets_cache)


def hub_dir_name(model_id: str) -> str:
    """Folder name the HF hub cache uses for a model: ``org/name`` -> ``models--org--name``."""
    return "models--" + model_id.replace("/", "--")


def model_id_from_hub_dir(dir_name: str) -> str:
    """Inverse of :func:`hub_dir_name`: ``models--org--name`` -> ``org/name``."""
    return dir_name[len("models--"):].replace("--", "/", 1)
