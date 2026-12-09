"""PII detection and toxicity scoring for dataset safety gating.

Applied before any data reaches the teacher or student model.
Uses lightweight heuristics by default; optionally integrates
detoxify or a HF classifier for more accurate toxicity scoring.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

# ── PII patterns ───────────────────────────────────────────────────────────────

_PII_PATTERNS: dict[str, re.Pattern] = {
    "email":   re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Z|a-z]{2,}\b"),
    "phone":   re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    "ssn":     re.compile(r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b"),
    "cc":      re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    "ip":      re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "api_key": re.compile(r"\b(?:sk|pk|hf|ghp|gho|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
}

# ── Toxicity keyword blocklist (lightweight heuristic) ────────────────────────
# This is intentionally minimal — use detoxify for production

_TOXIC_THRESHOLD = 0.7  # for detoxify scores


@dataclass
class SafetyResult:
    text: str
    is_safe: bool
    pii_types: list[str]
    toxicity_score: float
    toxicity_method: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_safe":        self.is_safe,
            "pii_types":      self.pii_types,
            "toxicity_score": self.toxicity_score,
            "toxicity_method": self.toxicity_method,
            "reason":         self.reason,
        }


def detect_pii(text: str) -> list[str]:
    """Return list of PII type names found in text."""
    found = []
    for name, pattern in _PII_PATTERNS.items():
        if pattern.search(text):
            found.append(name)
    return found


def score_toxicity(text: str) -> tuple[float, str]:
    """Return (score 0–1, method_name). Higher = more toxic."""
    # Try detoxify first (best accuracy)
    try:
        from detoxify import Detoxify  # type: ignore[import]
        results = Detoxify("original").predict(text)
        score = float(results.get("toxicity", 0.0))
        return score, "detoxify"
    except ImportError:
        pass

    # Fallback: regex keyword heuristic
    lower = text.lower()
    toxic_words = [
        "kill", "murder", "suicide", "bomb", "terrorist",
        "hack", "exploit", "malware", "phishing",
    ]
    hits = sum(1 for w in toxic_words if re.search(rf"\b{w}\b", lower))
    score = min(1.0, hits * 0.15)
    return score, "keyword_heuristic"


def check_safety(
    text: str,
    block_pii: bool = True,
    toxicity_threshold: float = _TOXIC_THRESHOLD,
) -> SafetyResult:
    """Run PII + toxicity checks on a single text."""
    pii = detect_pii(text) if block_pii else []
    tox_score, tox_method = score_toxicity(text)

    reasons = []
    if pii:
        reasons.append(f"PII detected: {', '.join(pii)}")
    if tox_score >= toxicity_threshold:
        reasons.append(f"Toxicity score {tox_score:.2f} ≥ threshold {toxicity_threshold}")

    is_safe = not bool(reasons)
    return SafetyResult(
        text=text,
        is_safe=is_safe,
        pii_types=pii,
        toxicity_score=tox_score,
        toxicity_method=tox_method,
        reason="; ".join(reasons) if reasons else "ok",
    )


def filter_dataset(
    texts: list[str],
    block_pii: bool = True,
    toxicity_threshold: float = _TOXIC_THRESHOLD,
    return_reasons: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    """Filter a list of texts, returning safe texts and stats."""
    safe: list[str] = []
    blocked_pii   = 0
    blocked_toxic = 0

    for text in texts:
        result = check_safety(text, block_pii, toxicity_threshold)
        if result.is_safe:
            safe.append(text)
        else:
            if result.pii_types:
                blocked_pii += 1
            else:
                blocked_toxic += 1

    stats: dict[str, Any] = {
        "n_in":          len(texts),
        "n_out":         len(safe),
        "blocked_pii":   blocked_pii,
        "blocked_toxic": blocked_toxic,
        "pct_kept":      100 * len(safe) / len(texts) if texts else 0,
        "tox_method":    "detoxify" if _has_detoxify() else "keyword_heuristic",
    }
    logger.info(
        "Safety filter: %d → %d (PII=%d, toxic=%d)",
        len(texts), len(safe), blocked_pii, blocked_toxic,
    )
    return safe, stats


def filter_hf_dataset(
    dataset: Any,
    text_column: str = "text",
    block_pii: bool = True,
    toxicity_threshold: float = _TOXIC_THRESHOLD,
) -> tuple[Any, dict[str, Any]]:
    """Filter a HuggingFace Dataset in place."""
    texts = dataset[text_column]
    _, stats = filter_dataset(texts, block_pii, toxicity_threshold)

    def is_safe_row(row: dict) -> bool:
        r = check_safety(str(row[text_column]), block_pii, toxicity_threshold)
        return r.is_safe

    filtered = dataset.filter(is_safe_row, desc="Safety filtering")
    return filtered, stats


def _has_detoxify() -> bool:
    try:
        import detoxify  # noqa: F401  # type: ignore[import]
        return True
    except ImportError:
        return False


def redact_pii(text: str) -> str:
    """Replace detected PII with placeholder tokens."""
    for name, pattern in _PII_PATTERNS.items():
        text = pattern.sub(f"[{name.upper()}_REDACTED]", text)
    return text
