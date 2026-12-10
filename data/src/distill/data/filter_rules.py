"""Filter thresholds, scoring, and worker functions for dataset quality filtering."""
from __future__ import annotations

import re

from distill.infra.config import cfg

from .pipeline import _extract_pair, distinct2, is_refusal, is_noise

MIN_INSTRUCTION_WORDS = cfg.filter.min_instruction_words
MAX_INSTRUCTION_WORDS = cfg.filter.max_instruction_words
MIN_RESPONSE_WORDS = cfg.filter.min_response_words
MAX_RESPONSE_WORDS = cfg.filter.max_response_words
MIN_DISTINCT2 = cfg.filter.min_distinct2
JACCARD_DEDUP_THRESHOLD = cfg.filter.max_jaccard

# Why an example was rejected -> short label for the pass-1 log line. The worker returns the key;
# filter.py counts them in this order.
REASON_EMPTY = "filtered_empty"
REASON_INSTRUCTION_LENGTH = "filtered_instruction_length"
REASON_RESPONSE_LENGTH = "filtered_response_length"
REASON_REFUSAL = "filtered_refusal"
REASON_NOISE = "filtered_noise"
REASON_DISTINCT2 = "filtered_distinct2"
FILTER_REASONS = {
    REASON_EMPTY: "empty",
    REASON_INSTRUCTION_LENGTH: "instr_len",
    REASON_RESPONSE_LENGTH: "resp_len",
    REASON_REFUSAL: "refusal",
    REASON_NOISE: "noise",
    REASON_DISTINCT2: "d2",
}

TASK_VERBS = {
    "explain", "describe", "compare", "analyze", "list", "write", "create",
    "summarize", "calculate", "solve", "translate", "classify", "define",
    "evaluate", "discuss", "identify", "generate", "convert", "implement",
    "design", "suggest", "outline", "provide", "demonstrate",
}
QUESTION_WORDS = {"what", "why", "how", "when", "where", "who", "which"}


def score_example(instruction: str, response: str) -> float:
    """
    Composite quality score (higher = better).
    Combines: bigram diversity, sentence-level variety, instruction complexity,
    specificity signals (numbers, structure), task-verb and question presence.
    """
    r_toks = response.split()
    i_toks = instruction.lower().split()
    d2 = distinct2(response)

    sentences = [s.strip() for s in re.split(r"[.!?]+", response) if len(s.strip()) > 8]
    sent_div = len({s.lower() for s in sentences}) / max(len(sentences), 1)

    has_numbers = bool(re.search(r"\b\d+(?:\.\d+)?\b", response))
    has_structure = bool(re.search(r"(?:\n[-•*]|\n\d+\.|\`\`\`)", response))
    specificity = (0.05 if has_numbers else 0.0) + (0.05 if has_structure else 0.0)

    task_bonus = 0.10 if any(w in TASK_VERBS for w in i_toks) else 0.0
    question_bonus = 0.05 if any(w in QUESTION_WORDS for w in i_toks) else 0.0
    i_len_score = min(len(i_toks), 50) / 50 * 0.10

    r_len_score = d2 * min(len(r_toks), 300) / 300 * 0.50

    return r_len_score + sent_div * 0.10 + i_len_score + task_bonus + question_bonus + specificity


def _filter_one(args):
    """Pass 1 worker. Returns (reject_key, None) or (None, item_dict).

    Scoring is intentionally excluded — it runs as a separate pass only on
    survivors and only when --target requires top-N selection.
    """
    ex, min_instr, max_instr, min_resp, max_resp, min_d2 = args
    instruction, response = _extract_pair(ex)
    if not instruction or not response:
        return REASON_EMPTY, None
    i_words = len(instruction.split())
    r_words = len(response.split())
    if i_words < min_instr or i_words > max_instr:
        return REASON_INSTRUCTION_LENGTH, None
    if r_words < min_resp or r_words > max_resp:
        return REASON_RESPONSE_LENGTH, None
    if is_refusal(response):
        return REASON_REFUSAL, None
    if is_noise(response):
        return REASON_NOISE, None
    if distinct2(response) < min_d2:
        return REASON_DISTINCT2, None
    return None, {
        "instruction": instruction,
        "input": ex.get("input", "").strip() if hasattr(ex, "get") else "",
        "output": response,
    }


def _score_one(item):
    """Pass 3 worker: score a single already-filtered item."""
    return score_example(item["instruction"], item["output"])
