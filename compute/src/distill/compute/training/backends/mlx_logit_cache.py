"""Disk cache for the frozen teacher's top-K logits, so a rerun on the same teacher and data skips the precompute.

The teacher never changes during a run and the logits depend only on (teacher weights, token ids, K), so the key is a
hash of exactly those. Any change to the teacher files, the dataset sample, the tokenizer or max length gives a new key.
The cache is an optimization: a missing, unreadable or unwritable cache is logged at warning level and the logits are
computed as before.
"""
from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

import numpy as np

from distill.infra.artifacts import HF_CONFIG_FILE, MLX_WEIGHTS_GLOB

LOG = logging.getLogger(__name__)
_FORMAT = 1  # bump when the on-disk layout changes
_FILES = ("*.safetensors", MLX_WEIGHTS_GLOB, HF_CONFIG_FILE)


def teacher_fingerprint(teacher_path: str | Path) -> str:
    """Hash of the teacher's weight/config files (name, size, mtime), so retrained or replaced weights miss the cache."""
    root = Path(teacher_path)
    h = hashlib.sha256(str(root.resolve()).encode())
    for pattern in _FILES:
        for f in sorted(root.glob(pattern)):
            st = f.stat()
            h.update(f"{f.name}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()


def cache_key(fingerprint: str, input_ids: np.ndarray, k: int) -> str:
    h = hashlib.sha256(f"v{_FORMAT}:{fingerprint}:{k}:{input_ids.shape}".encode())
    h.update(np.ascontiguousarray(input_ids).tobytes())
    return h.hexdigest()[:32]


def load(cache_dir: Path, key: str, n: int, t: int, k: int):
    """(values, indices) if a valid entry exists, else None. A bad entry is logged and ignored, never trusted."""
    path = cache_dir / f"{key}.npz"
    if not path.exists():
        return None
    try:
        with np.load(path) as z:
            values, indices = z["values"], z["indices"]
        if values.shape != (n, t, k) or indices.shape != (n, t, k):
            raise ValueError(f"shape {values.shape}/{indices.shape}, expected {(n, t, k)}")
        return values, indices
    except Exception as exc:  # corrupt/partial/foreign file: recompute rather than train on bad logits
        LOG.warning("teacher logit cache entry %s unusable, recomputing: %s: %s", path.name, type(exc).__name__, exc)
        return None


def save(cache_dir: Path, key: str, values: np.ndarray, indices: np.ndarray) -> None:
    """Atomic write (tmp then rename) so a crash never leaves a half-written entry under the real name."""
    path = cache_dir / f"{key}.npz"
    tmp = cache_dir / f".{key}.{os.getpid()}.tmp.npz"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(tmp, values=values, indices=indices)
        os.replace(tmp, path)
        LOG.info("teacher logits cached on disk: %s (%.0f MB)", path.name, path.stat().st_size / 1e6)
    except OSError as exc:
        LOG.warning("could not write teacher logit cache %s: %s", path.name, exc)
        try:
            tmp.unlink(missing_ok=True)
        except OSError as cleanup_exc:
            LOG.warning("could not remove partial cache file %s: %s", tmp.name, cleanup_exc)
