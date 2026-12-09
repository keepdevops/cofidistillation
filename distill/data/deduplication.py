"""Near-duplicate removal using MinHash LSH.

Filters a HuggingFace dataset or list of text strings, removing examples
whose Jaccard similarity exceeds a configurable threshold. Uses datasketch
when available, falls back to a simpler shingle-hash approach.
"""
from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_THRESHOLD = 0.85
_DEFAULT_NUM_PERM  = 128
_SHINGLE_SIZE      = 5


# ── MinHash via datasketch ─────────────────────────────────────────────────────

def _has_datasketch() -> bool:
    try:
        import datasketch  # noqa: F401  # type: ignore[import]
        return True
    except ImportError:
        return False


def _minhash_dedup(
    texts: list[str],
    threshold: float,
    num_perm: int,
) -> list[bool]:
    """Return keep[i] = True if texts[i] should be kept (datasketch path)."""
    from datasketch import MinHash, MinHashLSH  # type: ignore[import]

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    keep = [True] * len(texts)

    for i, text in enumerate(texts):
        m = MinHash(num_perm=num_perm)
        for shingle in _shingles(text):
            m.update(shingle.encode())
        key = f"doc_{i}"
        try:
            results = lsh.query(m)
            if results:
                keep[i] = False
            else:
                lsh.insert(key, m)
        except Exception as exc:
            logger.debug("MinHash query error at %d: %s", i, exc)

    return keep


# ── Fallback: shingle-hash deduplication ──────────────────────────────────────

def _shingle_hash_dedup(texts: list[str], threshold: float) -> list[bool]:
    """Simple shingle-set Jaccard dedup without datasketch."""
    def sig(text: str) -> frozenset[int]:
        return frozenset(
            int(hashlib.md5(s.encode()).hexdigest(), 16) % (2 ** 32)
            for s in _shingles(text)
        )

    keep = [True] * len(texts)
    sigs: list[frozenset] = [sig(t) for t in texts]

    for i in range(len(texts)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(texts)):
            if not keep[j]:
                continue
            a, b = sigs[i], sigs[j]
            if not a or not b:
                continue
            jaccard = len(a & b) / len(a | b)
            if jaccard >= threshold:
                keep[j] = False

    return keep


def _shingles(text: str, k: int = _SHINGLE_SIZE) -> list[str]:
    words = text.lower().split()
    return [" ".join(words[i:i + k]) for i in range(max(1, len(words) - k + 1))]


# ── Public API ─────────────────────────────────────────────────────────────────

def deduplicate_texts(
    texts: list[str],
    threshold: float = _DEFAULT_THRESHOLD,
    num_perm: int = _DEFAULT_NUM_PERM,
) -> tuple[list[str], dict[str, Any]]:
    """Remove near-duplicates from a list of strings.

    Returns (deduplicated_texts, stats_dict).
    """
    n_in = len(texts)
    if n_in == 0:
        return [], {"n_in": 0, "n_out": 0, "removed": 0, "method": "none"}

    if _has_datasketch():
        keep = _minhash_dedup(texts, threshold, num_perm)
        method = "minhash_lsh"
    else:
        logger.info("datasketch not found — using shingle-hash dedup (slower for large sets)")
        keep = _shingle_hash_dedup(texts, threshold)
        method = "shingle_hash"

    out = [t for t, k in zip(texts, keep) if k]
    stats = {
        "n_in":    n_in,
        "n_out":   len(out),
        "removed": n_in - len(out),
        "pct_kept": 100 * len(out) / n_in if n_in else 0,
        "method":  method,
        "threshold": threshold,
    }
    logger.info(
        "Dedup: %d → %d (removed %d, %.1f%% kept, method=%s)",
        n_in, len(out), stats["removed"], stats["pct_kept"], method,
    )
    return out, stats


def deduplicate_dataset(
    dataset: Any,
    text_column: str = "text",
    threshold: float = _DEFAULT_THRESHOLD,
    num_perm: int = _DEFAULT_NUM_PERM,
) -> tuple[Any, dict[str, Any]]:
    """Deduplicate a HuggingFace Dataset on the given text column."""
    texts = dataset[text_column]
    _, stats = deduplicate_texts(texts, threshold, num_perm)

    if _has_datasketch():
        keep = _minhash_dedup(texts, threshold, num_perm)
    else:
        keep = _shingle_hash_dedup(texts, threshold)

    filtered = dataset.select([i for i, k in enumerate(keep) if k])
    return filtered, stats


def exact_dedup(texts: list[str]) -> tuple[list[str], int]:
    """Remove exact duplicates (normalised whitespace + lowercase)."""
    seen: set[str] = set()
    out: list[str] = []
    for t in texts:
        key = " ".join(t.lower().split())
        if key not in seen:
            seen.add(key)
            out.append(t)
    return out, len(texts) - len(out)
