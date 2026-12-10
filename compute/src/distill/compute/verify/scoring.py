"""Per-row answer scorers. Strict on purpose: 'Not positive' must not score as Positive."""
from __future__ import annotations

import json
import logging
import re

from distill.infra.log_once import warn_once

from distill.compute.verify.schema import EvalRow

LOG = logging.getLogger(__name__)
_NEGATIONS = {"not", "no", "never", "isn't", "wasn't", "aren't", "don't", "doesn't", "neither", "nor"}
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def norm(text: str) -> str:
    return " ".join(text.strip().strip(".!\"'`").lower().split())


def score_exact(pred: str, row: EvalRow) -> bool:
    return norm(pred) == norm(row.expected)


def _negated(words: list[str], i: int) -> bool:
    return any(w.strip(",.;:") in _NEGATIONS for w in words[max(0, i - 3):i])


def score_label(pred: str, row: EvalRow) -> bool:
    """Correct if the answer is a label, or names exactly one label that is not negated."""
    labels = {norm(c) for c in (row.choices or [])}
    answer = norm(pred)
    if answer in labels:
        return answer == norm(row.expected)
    words = answer.split()
    hits = {}
    for label in labels:
        for m in re.finditer(rf"\b{re.escape(label)}\b", answer):
            hits.setdefault(label, []).append(len(answer[:m.start()].split()))
    if len(hits) != 1:
        return False
    label, positions = next(iter(hits.items()))
    if any(_negated(words, p) for p in positions):
        return False
    return label == norm(row.expected)


def _leaves(value) -> list[str]:
    if isinstance(value, dict):
        return [x for v in value.values() for x in _leaves(v)]
    if isinstance(value, list):
        return [x for v in value for x in _leaves(v)]
    return [norm(str(value))]


def parse_json_answer(pred: str):
    """First JSON object or array in the text (code fences stripped), or None if none parses."""
    fenced = _FENCE.search(pred)
    text = fenced.group(1) if fenced else pred
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                return decoder.raw_decode(text[i:])[0]
            except json.JSONDecodeError as exc:
                warn_once(LOG, "verify.scoring.json", "model output has a bracket that is not JSON (offset %d): %s", i, exc)
    return None


def score_json_value(pred: str, row: EvalRow) -> bool:
    parsed = parse_json_answer(pred)
    return parsed is not None and norm(row.expected) in _leaves(parsed)


SCORERS = {"exact": score_exact, "label": score_label, "json_value": score_json_value}


def score(pred: str, row: EvalRow) -> bool:
    return SCORERS[row.match](pred, row)
