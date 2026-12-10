"""Shared argparse fragments for training/eval CLIs."""

from __future__ import annotations

import argparse
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from distill.infra.paths import HF_DATASETS_CACHE_VAR, HF_HOME_VAR


def add_offline_arg(p: argparse.ArgumentParser) -> None:
    """--offline: stay off the network (the CLI applies it with ``apply_offline_env``)."""
    p.add_argument(
        "--offline",
        action="store_true",
        help="Do not use the network (sets HF hub/datasets offline env)",
    )


def add_cache_and_offline(p: argparse.ArgumentParser) -> None:
    """--cache_dir and --offline (shared by eval, filtering, and several distill scripts)."""
    p.add_argument("--cache_dir", type=str, default=None)
    add_offline_arg(p)


# Everything that must be set for the HF libraries to stay off the network.
DATASETS_OFFLINE_VAR = "HF_DATASETS_OFFLINE"
OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", DATASETS_OFFLINE_VAR: "1", "TRANSFORMERS_OFFLINE": "1"}


def apply_offline_env(offline: bool = False) -> bool:
    """Switch the HF libraries offline if asked to, or if HF_HUB_OFFLINE=1 is already set. Returns the result."""
    offline = offline or os.environ.get("HF_HUB_OFFLINE") == "1"
    if offline:
        os.environ.update(OFFLINE_ENV)
    return offline


@contextmanager
def hf_datasets_offline() -> Iterator[None]:
    """Keep ``datasets`` off the network inside the block; the previous value comes back even on error."""
    previous = os.environ.get(DATASETS_OFFLINE_VAR)
    os.environ[DATASETS_OFFLINE_VAR] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(DATASETS_OFFLINE_VAR, None)
        else:
            os.environ[DATASETS_OFFLINE_VAR] = previous


def model_cache_dir(args: argparse.Namespace) -> str | None:
    """Where to cache models: $HF_HOME if set, else ``--cache_dir``."""
    return os.environ.get(HF_HOME_VAR) or args.cache_dir


def datasets_cache_dir(args: argparse.Namespace) -> str | None:
    """Where to cache datasets: $HF_DATASETS_CACHE if set, else ``--cache_dir``."""
    return os.environ.get(HF_DATASETS_CACHE_VAR) or args.cache_dir
