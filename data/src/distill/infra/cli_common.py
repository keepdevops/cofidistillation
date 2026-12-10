"""Shared argparse fragments for training/eval CLIs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def add_cache_and_offline(p: argparse.ArgumentParser) -> None:
    """--cache_dir and --offline (shared by eval, filtering, and several distill scripts)."""
    p.add_argument("--cache_dir", type=str, default=None)
    p.add_argument(
        "--offline",
        action="store_true",
        help="Do not use the network (sets HF hub/datasets offline env)",
    )


# Everything that must be set for the HF libraries to stay off the network.
OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def apply_offline_env(offline: bool = False) -> bool:
    """Switch the HF libraries offline if asked to, or if HF_HUB_OFFLINE=1 is already set. Returns the result."""
    offline = offline or os.environ.get("HF_HUB_OFFLINE") == "1"
    if offline:
        os.environ.update(OFFLINE_ENV)
    return offline


def model_cache_dir(args: argparse.Namespace) -> str | None:
    """Where to cache models: $HF_HOME if set, else ``--cache_dir``."""
    return os.environ.get("HF_HOME") or args.cache_dir


def datasets_cache_dir(args: argparse.Namespace) -> str | None:
    """Where to cache datasets: $HF_DATASETS_CACHE if set, else ``--cache_dir``."""
    return os.environ.get("HF_DATASETS_CACHE") or args.cache_dir
