"""judge_quality gate: a local judge model grades the student's and the teacher's answers 1-10 against the reference.

The gate is student score / teacher score (paired over rows): an absolute floor such as 7 is unreachable on a task
where the teacher itself is only 55% accurate, so it would fail every run for the wrong reason.

A judge is only worth its score if it can tell right from wrong, so the same run grades two controls first:
each row's own reference answer (must score high) and another row's reference answer (must score low). If
the judge fails either, or too many replies have no parsable score, ``judge_quality`` is NOT_CHECKED
instead of reporting a number nobody should trust. The judge is a GGUF served by llama-server on a spare
port, loaded only after the HF models are freed. No torch is imported here.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

from pydantic import ValidationError

from distill.infra.config import cfg

from distill.compute.verify.gates_gguf import chat, free_port
from distill.compute.verify.gates_paired import paired_bootstrap, verdict
from distill.compute.verify.result import GateResult, failed, passed, unchecked
from distill.compute.verify.schema import EvalRow

LOG = logging.getLogger(__name__)
QUALITY, RELIABILITY = "judge_quality", "judge_reliability"
SYSTEM = "You are a strict, consistent grader. You grade answers against a reference and reply in the requested format only."
TEMPLATE = ("Question:\n{prompt}\n\nReference answer:\n{expected}\n\nResponse to grade:\n{response}\n\n"
            "Grade how well the response answers the question compared with the reference answer, from 1 "
            "(wrong or unrelated) to 10 (fully correct). Reply with only: Score: <number>")
_SCORE = re.compile(r"score\s*[:=]\s*(\d{1,2})(?:\s*/\s*10)?\b", re.IGNORECASE)


def parse_score(reply: str) -> int | None:
    """The score from a reply that says ``Score: N`` with N in 1-10; anything else is None, never a guess."""
    m = _SCORE.search(reply or "")
    if not m:
        return None
    n = int(m.group(1))
    return n if 1 <= n <= 10 else None


def grade_all(port: int, rows: list[EvalRow], responses: list[str]) -> list[int | None]:
    return [parse_score(chat(port, [{"role": "system", "content": SYSTEM},
                                   {"role": "user", "content": TEMPLATE.format(prompt=r.prompt, expected=r.expected, response=resp)}], 16))
            for r, resp in zip(rows, responses)]


def mismatched_answer(rows: list[EvalRow], i: int) -> str:
    """Another row's reference answer that differs from row i's, so it is known to be wrong for row i."""
    for step in range(1, len(rows)):
        other = rows[(i + step) % len(rows)].expected
        if other != rows[i].expected:
            return other
    raise ValueError("every eval row has the same reference answer, so there is no known-wrong answer to test the judge with")


def _mean(scores: list[int | None]) -> float | None:
    got = [s for s in scores if s is not None]
    return sum(got) / len(got) if got else None


def decide(student: list[int | None], teacher: list[int | None], good: list[int | None], bad: list[int | None]) -> list[GateResult]:
    """Turn the grades into the reliability gate and the quality gate (student score / teacher score, same judge)."""
    v = cfg.verify
    every = student + teacher + good + bad
    missing = 100 * sum(s is None for s in every) / len(every)
    g, b = _mean(good), _mean(bad)
    if missing > v.max_judge_unparseable_pct or g is None or b is None:
        detail = f"{missing:.0f}% of judge replies had no parsable score (limit {v.max_judge_unparseable_pct}%)"
        return [failed(RELIABILITY, detail, missing, v.max_judge_unparseable_pct), unchecked(QUALITY, "judge not trusted: " + detail)]
    detail = (f"reference answers scored {g:.1f} (need >= {v.judge_good_min}), mismatched answers {b:.1f} "
              f"(need <= {v.judge_bad_max}), {missing:.1f}% unparsable")
    if g < v.judge_good_min or b > v.judge_bad_max:
        return [failed(RELIABILITY, detail), unchecked(QUALITY, "judge not trusted: " + detail)]
    pairs = [(float(s), float(t)) for s, t in zip(student, teacher) if s is not None and t is not None]
    if not pairs:
        return [passed(RELIABILITY, detail), failed(QUALITY, "the judge returned no score for any student/teacher answer pair")]
    s_scores, t_scores = [p[0] for p in pairs], [p[1] for p in pairs]
    s_mean, t_mean = sum(s_scores) / len(pairs), sum(t_scores) / len(pairs)
    lo, hi, _ = paired_bootstrap(s_scores, t_scores, lambda s, t: s / t)
    d = (f"judge scored the student {s_mean:.2f}/10 and the teacher {t_mean:.2f}/10 = {s_mean / t_mean:.3f}, "
         f"{v.ci_level:.0%} paired interval [{lo:.3f}, {hi:.3f}] over {len(pairs)} rows")
    return [passed(RELIABILITY, detail), verdict(QUALITY, lo, hi, v.min_judge_retention, d, s_mean / t_mean)]


def run(judge_gguf: str | None, rows: list[EvalRow], student_texts: list[str] | None,
        teacher_texts: list[str] | None) -> list[GateResult]:
    from distill.compute.backends.cpp_utils import LlamaServer

    if not judge_gguf:
        return [unchecked(RELIABILITY, "no --judge"), unchecked(QUALITY, "no --judge: pass a GGUF judge model (a different family from the teacher and student)")]
    if not Path(judge_gguf).is_file():
        return [failed(RELIABILITY, f"judge model not found: {judge_gguf}"), unchecked(QUALITY, "no judge")]
    if not (student_texts and teacher_texts) or len(student_texts) != len(rows) or len(teacher_texts) != len(rows):
        return [unchecked(RELIABILITY, "no answers"), unchecked(QUALITY, "the student's and teacher's answers were not both recorded")]
    k = min(cfg.verify.judge_control_rows, len(rows))
    control = rows[:k]
    mismatched = [mismatched_answer(rows, i) for i in range(k)]
    try:
        port = free_port()
        with LlamaServer(judge_gguf, port=port, n_parallel=1, ctx_size=4096):
            good = grade_all(port, control, [r.expected for r in control])
            bad = grade_all(port, control, mismatched)
            student = grade_all(port, rows, student_texts)
            teacher = grade_all(port, rows, teacher_texts)
    except (RuntimeError, OSError, TimeoutError, ValidationError, ValueError) as exc:
        LOG.error("judge run failed: %s", exc, exc_info=True)
        return [failed(RELIABILITY, f"{type(exc).__name__}: {str(exc)[:300]}"), unchecked(QUALITY, "the judge could not run")]
    return decide(student, teacher, good, bad)
