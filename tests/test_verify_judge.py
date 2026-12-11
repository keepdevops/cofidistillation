"""judge_quality: score parsing, the trust controls, and the verdicts, with the judge server faked."""
from __future__ import annotations

import pytest

from distill.compute.verify import gates_judge as gj
from distill.compute.verify.result import FAIL, NOT_CHECKED, PASS
from distill.compute.verify.schema import EvalRow


def rows(n=6, labels=("positive", "negative", "neutral")):
    return [EvalRow(prompt=f"q{i}", expected=labels[i % len(labels)], match="exact") for i in range(n)]


@pytest.mark.parametrize("reply,want", [("Score: 7", 7), ("score: 10", 10), ("Score: 8/10", 8), (" SCORE = 3 ", 3),
                                        ("Score: 0", None), ("Score: 11", None), ("I'd say 7", None), ("", None),
                                        ("Score: seven", None)])
def test_parse_score_accepts_only_a_labelled_1_to_10(reply, want):
    assert gj.parse_score(reply) == want


def test_a_student_scoring_like_the_teacher_passes():
    r = gj.decide([9, 3, 9, 9] * 30, [9, 4, 9, 9] * 30, [10] * 20, [1] * 20)
    assert [g.status for g in r] == [PASS, PASS]


def test_the_absolute_score_is_not_the_bar_a_weak_teacher_sets_it():
    """Both score ~5.5/10, as a 55% accurate task does; an absolute 7.0 floor would fail this, the ratio does not."""
    ones_and_tens = [10, 1, 10, 1, 10, 1, 10, 1, 10, 10, 1, 1] * 10
    r = gj.decide(ones_and_tens, list(ones_and_tens), [10] * 20, [1] * 20)
    assert r[1].status == PASS and "5." in r[1].detail


def test_a_student_far_below_the_teacher_fails_quality():
    r = gj.decide([1, 2, 1, 2] * 30, [9, 8, 9, 8] * 30, [10] * 20, [1] * 20)
    assert r[0].status == PASS and r[1].status == FAIL


def test_a_noisy_gap_near_the_cutoff_is_inconclusive():
    student = [10, 1, 10, 1, 10, 10, 1, 1] * 5
    teacher = [10, 1, 10, 10, 10, 10, 1, 1] * 5
    assert gj.decide(student, teacher, [10] * 10, [1] * 10)[1].status == NOT_CHECKED


def test_a_judge_that_overrates_wrong_answers_is_not_trusted():
    r = gj.decide([9] * 30, [9] * 30, [10] * 20, [8] * 20)
    assert r[0].status == FAIL and r[1].status == NOT_CHECKED and "not trusted" in r[1].detail


def test_a_judge_that_underrates_the_reference_is_not_trusted():
    assert gj.decide([9] * 30, [9] * 30, [5] * 20, [1] * 20)[0].status == FAIL


def test_too_many_unparsable_replies_is_not_trusted():
    r = gj.decide([None] * 20 + [8] * 10, [8] * 30, [10] * 10, [1] * 10)
    assert r[0].status == FAIL and r[1].status == NOT_CHECKED


def test_no_judge_given_is_not_checked():
    assert [g.status for g in gj.run(None, rows(), ["a"] * 6, ["a"] * 6)] == [NOT_CHECKED, NOT_CHECKED]


def test_missing_judge_file_is_a_fail(tmp_path):
    assert gj.run(str(tmp_path / "nope.gguf"), rows(), ["a"] * 6, ["a"] * 6)[0].status == FAIL


def test_the_mismatched_control_is_always_a_different_reference():
    rs = rows(9)
    assert all(gj.mismatched_answer(rs, i) != rs[i].expected for i in range(9))


def test_a_set_with_one_repeated_answer_cannot_build_the_control():
    with pytest.raises(ValueError):
        gj.mismatched_answer(rows(4, ("positive",)), 0)


def test_end_to_end_with_a_fake_server(monkeypatch, tmp_path):
    """The judge sees the reference as the response for the good control and the other row's for the bad one."""
    from distill.compute.backends import cpp_utils

    class Fake:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_chat(port, messages, max_tokens):
        text = messages[1]["content"]
        ref = text.split("Reference answer:\n")[1].split("\n\n")[0]
        resp = text.split("Response to grade:\n")[1].split("\n\n")[0]
        return f"Score: {10 if ref == resp else 1}"

    judge = tmp_path / "j.gguf"
    judge.write_bytes(b"0")
    monkeypatch.setattr(cpp_utils, "LlamaServer", Fake)
    monkeypatch.setattr(gj, "chat", fake_chat)
    monkeypatch.setattr(gj, "free_port", lambda: 1)
    rs = rows(30)
    perfect = [x.expected for x in rs]
    assert [g.status for g in gj.run(str(judge), rs, perfect, perfect)] == [PASS, PASS]       # student == teacher
    r = gj.run(str(judge), rs, ["wrong"] * 30, perfect)                                     # student always wrong
    assert r[0].status == PASS and r[1].status == FAIL
    assert gj.run(str(judge), rs, perfect, None)[1].status == NOT_CHECKED
