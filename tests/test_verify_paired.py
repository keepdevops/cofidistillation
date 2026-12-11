"""Paired-test gates: exact McNemar values, interval behaviour, and the three-way verdict."""
from __future__ import annotations

import math

import pytest

from distill.compute.verify import gates_paired as gp
from distill.compute.verify.result import FAIL, NOT_CHECKED, PASS


def vec(correct: int, n: int, offset: int = 0) -> list[bool]:
    """n rows with ``correct`` right, starting at ``offset`` so two vectors can overlap partly."""
    return [(i - offset) % n < correct for i in range(n)]


def test_mcnemar_exact_matches_hand_computed_binomial():
    a = [True] * 10 + [False] * 2 + [True] * 5
    b = [False] * 10 + [True] * 2 + [True] * 5
    only_a, only_b, p = gp.mcnemar_exact(a, b)
    assert (only_a, only_b) == (10, 2)
    assert p == pytest.approx(2 * (1 + 12 + 66) / 4096)


def test_mcnemar_with_no_disagreement_is_p_one():
    assert gp.mcnemar_exact([True, False], [True, False]) == (0, 0, 1.0)


def test_mcnemar_p_is_capped_at_one():
    assert gp.mcnemar_exact([True, False], [False, True])[2] == 1.0


def test_identical_models_have_a_zero_width_gain_interval():
    h = vec(120, 240)
    lo, hi, _ = gp.paired_bootstrap(h, h, lambda s, b: 100 * (s - b))
    assert lo == hi == 0.0


def test_interval_is_deterministic_for_a_fixed_seed():
    a, b = vec(126, 240), vec(132, 240, offset=40)
    assert gp.paired_bootstrap(a, b, lambda s, t: s / t) == gp.paired_bootstrap(a, b, lambda s, t: s / t)


def test_interval_contains_the_point_estimate_and_is_wider_at_small_n():
    big = gp.paired_bootstrap(vec(525, 1000), vec(550, 1000, 300), lambda s, t: s / t)
    small = gp.paired_bootstrap(vec(126, 240), vec(132, 240, 60), lambda s, t: s / t)
    assert big[0] < 0.525 / 0.55 < big[1]
    assert small[1] - small[0] > big[1] - big[0]


def test_mismatched_or_empty_vectors_are_rejected():
    with pytest.raises(ValueError):
        gp.paired_bootstrap([True], [True, False], lambda s, b: s)
    with pytest.raises(ValueError):
        gp.paired_bootstrap([], [], lambda s, b: s)


def test_retention_barely_under_the_cutoff_is_inconclusive_not_a_fail():
    """The real case: 49.2% vs 55.0% is 0.894, which the point gate fails on a 0.3 point miss."""
    r = gp.retention_ci(vec(132, 240, 60), vec(118, 240))
    assert r.status == NOT_CHECKED and "straddles" in r.detail


def test_retention_of_a_good_student_on_240_rows_cannot_be_proven():
    r = gp.retention_ci(vec(132, 240, 60), vec(126, 240))     # 0.955, the FinGPT student
    assert r.status == NOT_CHECKED


def test_retention_proven_with_enough_rows():
    r = gp.retention_ci(vec(5500, 10000, 3000), vec(5400, 10000))
    assert r.status == PASS and "whole interval clears" in r.detail


def test_clearly_collapsed_student_fails_retention():
    r = gp.retention_ci(vec(132, 240, 60), vec(45, 240))      # 18.8% vs 55%
    assert r.status == FAIL and r.value == pytest.approx(45 / 132)


def test_teacher_at_zero_is_a_fail_not_a_division_error():
    assert gp.retention_ci([False] * 50, vec(10, 50)).status == FAIL


def pair(both: int, only_a: int, only_b: int, neither: int) -> tuple[list[bool], list[bool]]:
    """Per-row results with exactly this agreement structure."""
    a = [True] * both + [True] * only_a + [False] * only_b + [False] * neither
    b = [True] * both + [False] * only_a + [True] * only_b + [False] * neither
    return a, b


def test_gain_over_base_proven_inconclusive_and_failed():
    assert gp.gain_ci(*pair(80, 46, 5, 109)).status == PASS            # +17 points, 51 rows disagree
    assert gp.gain_ci(*pair(80, 40, 28, 92)).status == NOT_CHECKED     # +5 points but 68 rows disagree
    assert gp.gain_ci(*pair(80, 2, 40, 118)).status == FAIL            # well below the base


def test_a_small_gain_with_little_disagreement_is_a_real_miss():
    """+1.7 points from 6 vs 2 flipped rows is precisely measured, and below the 5 point bar."""
    r = gp.gain_ci(*pair(80, 6, 2, 152))
    assert r.status == FAIL and r.value == pytest.approx(100 * 4 / 240)


def test_a_modest_gain_with_few_flips_is_inconclusive_not_a_fail():
    """+4.2 points from 12 vs 2 flipped rows: the interval still reaches past 5."""
    assert gp.gain_ci(*pair(80, 12, 2, 146)).status == NOT_CHECKED


def test_gain_reports_the_mcnemar_counts():
    r = gp.gain_ci(*pair(80, 46, 5, 109))
    assert "student alone right on 46, base alone on 5" in r.detail


def test_gain_without_a_base_is_not_checked():
    assert gp.gain_ci(vec(10, 20), None).status == NOT_CHECKED
