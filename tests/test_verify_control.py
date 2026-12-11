"""distilled_vs_sft: a fair-control check on the manifests, then a paired test of distilled minus plain SFT."""
from __future__ import annotations

from distill.compute.verify import gates_control as gc
from distill.compute.verify.result import FAIL, NOT_CHECKED, PASS


def pair(both: int, only_a: int, only_b: int, neither: int):
    a = [True] * both + [True] * only_a + [False] * only_b + [False] * neither
    b = [True] * both + [False] * only_a + [True] * only_b + [False] * neither
    return a, b


def manifest(alpha: float, **over):
    m = {"dataset": "d", "student": "s", "seed": 11,
         "hyperparameters": {"alpha": alpha, "epochs": 1, "batch_size": 2, "max_samples": 3000, "lora_r": 8, "learning_rate": 2e-5}}
    for k, v in over.items():
        (m["hyperparameters"] if k in m["hyperparameters"] else m).update({k: v})
    return m


KD, SFT = manifest(0.1), manifest(1.0)


def test_teacher_helped_when_the_whole_interval_is_above_zero():
    d, c = pair(80, 50, 4, 106)
    r = gc.distilled_vs_sft(d, c, KD, SFT)
    assert r.status == PASS and "distilled alone right on 50, control alone on 4" in r.detail


def test_distillation_that_hurt_is_a_fail():
    d, c = pair(80, 4, 50, 106)
    assert gc.distilled_vs_sft(d, c, KD, SFT).status == FAIL


def test_the_real_case_a_few_points_either_way_is_inconclusive():
    d, c = pair(100, 26, 18, 96)      # +3.3 points but 44 rows disagree
    assert gc.distilled_vs_sft(d, c, KD, SFT).status == NOT_CHECKED


def test_no_control_is_not_checked():
    assert gc.distilled_vs_sft([True], None, KD, None).status == NOT_CHECKED


def test_missing_student_hits_is_not_checked():
    assert gc.distilled_vs_sft(None, [True], KD, SFT).status == NOT_CHECKED


def test_a_control_that_still_has_a_kd_term_is_not_a_control():
    d, c = pair(80, 50, 4, 106)
    r = gc.distilled_vs_sft(d, c, KD, manifest(0.5))
    assert r.status == NOT_CHECKED and "not a control" in r.detail


def test_swapped_roles_are_rejected():
    d, c = pair(80, 50, 4, 106)
    assert gc.distilled_vs_sft(d, c, SFT, KD).status == NOT_CHECKED


def test_different_data_seed_or_epochs_is_not_a_matched_control():
    d, c = pair(80, 50, 4, 106)
    for over in ({"dataset": "other"}, {"seed": 12}, {"epochs": 3}, {"student": "x"}):
        r = gc.distilled_vs_sft(d, c, KD, manifest(1.0, **over))
        assert r.status == NOT_CHECKED and "not a matched control" in r.detail, over


def test_different_learning_rates_still_run_but_are_flagged():
    d, c = pair(80, 50, 4, 106)
    r = gc.distilled_vs_sft(d, c, manifest(0.1, learning_rate=2e-4), SFT)
    assert r.status == PASS and "tuned separately" in r.detail


def test_manifest_without_alpha_is_not_checked():
    d, c = pair(80, 50, 4, 106)
    bare = {"dataset": "d", "student": "s", "seed": 11, "hyperparameters": {}}
    assert gc.distilled_vs_sft(d, c, bare, SFT).status == NOT_CHECKED
    assert gc.distilled_vs_sft(d, c, KD, None).status == NOT_CHECKED
