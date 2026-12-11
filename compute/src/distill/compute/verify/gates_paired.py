"""Paired-test gates: do the per-row results prove the retention and gain thresholds, or only hint at them?

The point-estimate gates compare one accuracy ratio to a cutoff, but at n=240 each accuracy carries a
standard error of about 3 points, so a 0.3-point miss decides PASS or FAIL. These gates resample the eval
rows (the same rows for both models, so the pairing is kept) and give three answers instead of two:
PASS when the whole confidence interval clears the threshold, FAIL when the whole interval is below it,
NOT_CHECKED when the interval straddles it (the eval set is too small to say).
Pure Python: no torch needed.
"""
from __future__ import annotations

import math
import random

from distill.infra.config import cfg

from distill.compute.verify.result import GateResult, failed, passed, unchecked


def _percentiles(values: list[float], level: float) -> tuple[float, float]:
    values = sorted(values)
    tail = (1 - level) / 2
    lo = values[max(0, math.floor(tail * len(values)))]
    hi = values[min(len(values) - 1, math.ceil((1 - tail) * len(values)) - 1)]
    return lo, hi


def paired_bootstrap(a: list[bool], b: list[bool], stat, iters: int | None = None,
                     level: float | None = None, seed: int | None = None) -> tuple[float, float, int]:
    """Confidence interval of ``stat(acc_a, acc_b)`` over resampled rows; returns (low, high, resamples used).

    ``a`` and ``b`` are per-row correctness for the same rows in the same order. Resamples where ``stat`` is
    undefined (it returns None, e.g. a ratio with a zero denominator) are dropped and counted out.
    """
    if len(a) != len(b) or not a:
        raise ValueError(f"paired vectors must be the same non-zero length, got {len(a)} and {len(b)}")
    v = cfg.verify
    iters = iters or v.bootstrap_iters
    level = level or v.ci_level
    rng = random.Random(v.bootstrap_seed if seed is None else seed)
    n = len(a)
    draws = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        s = stat(sum(a[i] for i in idx) / n, sum(b[i] for i in idx) / n)
        if s is not None:
            draws.append(s)
    if len(draws) < iters // 2:
        raise ValueError(f"statistic undefined in {iters - len(draws)} of {iters} resamples; the eval is degenerate")
    lo, hi = _percentiles(draws, level)
    return lo, hi, len(draws)


def mcnemar_exact(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    """Exact two-sided McNemar test on discordant rows: (only a right, only b right, p-value)."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return only_a, only_b, min(1.0, 2 * tail)


def _verdict(name: str, lo: float, hi: float, threshold: float, detail: str, point: float) -> GateResult:
    """PASS if the interval is above the threshold, FAIL if wholly below, otherwise NOT_CHECKED."""
    if lo >= threshold:
        return passed(name, detail + f"; the whole interval clears {threshold}", point, threshold)
    if hi < threshold:
        return failed(name, detail + f"; the whole interval is below {threshold}", point, threshold)
    return unchecked(name, detail + f"; the interval straddles {threshold}, so this eval set cannot decide it")


def retention_ci(teacher_hits: list[bool], student_hits: list[bool]) -> GateResult:
    """Student accuracy / teacher accuracy with a paired bootstrap interval, against ``min_retention``."""
    name, need, level = "retention_ci", cfg.verify.min_retention, cfg.verify.ci_level

    def ratio(s, t):
        return s / t if t > 0 else None

    n = len(student_hits)
    t_acc, s_acc = sum(teacher_hits) / n, sum(student_hits) / n
    if t_acc == 0:
        return failed(name, "teacher scored 0 on the eval set; the eval or the scorer is broken")
    lo, hi, used = paired_bootstrap(student_hits, teacher_hits, ratio)
    detail = f"retention {s_acc / t_acc:.3f}, {level:.0%} paired-bootstrap interval [{lo:.3f}, {hi:.3f}] over {n} rows ({used} resamples)"
    return _verdict(name, lo, hi, need, detail, s_acc / t_acc)


def gain_ci(student_hits: list[bool], base_hits: list[bool] | None) -> GateResult:
    """Student minus untrained-base accuracy in points, with a paired interval and McNemar p, against ``min_gain_over_base``."""
    name, need, level = "gain_ci", cfg.verify.min_gain_over_base, cfg.verify.ci_level
    if base_hits is None:
        return unchecked(name, "no base model id (pass --base, or use a LoRA adapter or a run manifest that names the student)")
    n = len(student_hits)
    gain = 100 * (sum(student_hits) - sum(base_hits)) / n
    lo, hi, used = paired_bootstrap(student_hits, base_hits, lambda s, b: 100 * (s - b))
    only_s, only_b, p = mcnemar_exact(student_hits, base_hits)
    detail = (f"gain {gain:+.1f} points, {level:.0%} paired interval [{lo:+.1f}, {hi:+.1f}] over {n} rows ({used} resamples); "
              f"McNemar: student alone right on {only_s}, base alone on {only_b}, p={p:.3g}")
    return _verdict(name, lo, hi, need, detail, gain)
