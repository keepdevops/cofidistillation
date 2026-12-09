"""The thermal OOM-risk rule, shared by the config models and the monitors."""
from __future__ import annotations


def risk_for_peak(peak: float, threshold: float = 85.0) -> str:
    """Classify a peak temperature as 'low' / 'medium' (>= 85% of threshold) / 'high'."""
    if peak >= threshold:
        return "high"
    if peak >= threshold * 0.85:
        return "medium"
    return "low"
