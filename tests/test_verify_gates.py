"""Planted-failure tests for distill.compute.verify: every gate must FAIL on bad input, not just PASS on good."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from distill.compute.verify import gates_capability as cap
from distill.compute.verify import gates_data as gd
from distill.compute.verify.result import FAIL, NOT_CHECKED, PASS, Report, failed, passed, run_gate, unchecked
from distill.compute.verify.schema import EvalRow, extract_prompt, load_eval_rows
from distill.compute.verify.scoring import score


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return str(path)


def row(match, expected, choices=None):
    return EvalRow(prompt="p", expected=expected, match=match, choices=choices)


# ---- scoring ----
LABELS = ["Positive", "Negative", "Neutral"]


@pytest.mark.parametrize("pred,ok", [
    ("Positive", True), ("positive.", True), ("The sentiment is Positive.", True),
    ("Not positive", False), ("Positive or Negative", False), ("it is not really positive", False),
    ("Negative", False), ("", False),
])
def test_label_scoring(pred, ok):
    assert score(pred, row("label", "Positive", LABELS)) is ok


@pytest.mark.parametrize("pred,ok", [
    ('{"entity": "Redondo"}', True), ('```json\n{"entity": "Redondo"}\n```', True),
    ('Sure! {"cluster": {"name": "redondo"}}', True),
    ("Redondo", False), ('{"entity": "Torrance"}', False), ('{"entity": "Redondo"', False),
])
def test_json_value_scoring(pred, ok):
    assert score(pred, row("json_value", "Redondo")) is ok


def test_exact_scoring_is_not_substring():
    assert score("4", row("exact", "4"))
    assert not score("The answer is 14", row("exact", "4"))


def test_label_row_requires_choices():
    with pytest.raises(ValueError):
        EvalRow(prompt="p", expected="x", match="label")


def test_eval_schema_rejects_bad_row(tmp_path):
    path = write_jsonl(tmp_path / "e.jsonl", [{"prompt": "p"}])
    with pytest.raises(ValueError, match="row 1"):
        load_eval_rows(path)


# ---- data isolation ----
def test_isolation_catches_same_prompt_different_answer(tmp_path):
    t = write_jsonl(tmp_path / "t.jsonl", [{"instruction": "What is the capital of France today?", "response": "Paris"}])
    e = write_jsonl(tmp_path / "e.jsonl", [{"prompt": "what is the capital   of France today?", "expected": "Paris, France"}])
    assert gd.check_data_isolation(t, e).status == FAIL


def test_isolation_catches_near_copy(tmp_path):
    base = "Explain in detail how a transformer attention head computes weights over the previous tokens in a sequence"
    t = write_jsonl(tmp_path / "t.jsonl", [{"instruction": base + " please"}])
    e = write_jsonl(tmp_path / "e.jsonl", [{"prompt": base, "expected": "x"}])
    assert gd.check_data_isolation(t, e).status == FAIL


def test_isolation_passes_disjoint_and_reports_counts(tmp_path):
    t = write_jsonl(tmp_path / "t.jsonl", [{"instruction": "Describe the water cycle for a ten year old child"}])
    e = write_jsonl(tmp_path / "e.jsonl", [{"prompt": "Write a haiku about compilers and static typing", "expected": "x"}])
    r = gd.check_data_isolation(t, e)
    assert r.status == PASS and "1 train x 1 eval" in r.detail


def test_isolation_fails_when_nothing_extractable(tmp_path):
    t = write_jsonl(tmp_path / "t.jsonl", [{"weird": 1}])
    e = write_jsonl(tmp_path / "e.jsonl", [{"weird": 2}])
    assert gd.check_data_isolation(t, e).status == FAIL


def test_isolation_fails_on_empty_sets(tmp_path):
    t = write_jsonl(tmp_path / "t.jsonl", [])
    e = write_jsonl(tmp_path / "e.jsonl", [])
    assert gd.check_data_isolation(t, e).status == FAIL


def test_extract_prompt_uses_only_user_turns():
    msgs = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "secret answer"}]}
    assert extract_prompt(msgs) == "hi"


def test_unreadable_jsonl_is_an_error(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text("{not json}\n")
    assert run_gate("g", lambda: gd.check_data_isolation(str(p), str(p))).status == FAIL


# ---- sft ----
def test_sft_flags_empty_and_truncated(tmp_path):
    p = write_jsonl(tmp_path / "t.jsonl", [
        {"instruction": "a", "response": "ok", "finish_reason": "stop"},
        {"instruction": "b", "response": "  ", "finish_reason": "stop"},
        {"instruction": "c", "response": "cut off", "finish_reason": "length"}])
    r = gd.check_sft_format(p)
    assert r.status == FAIL and "1 empty" in r.detail and "1 truncated" in r.detail


def test_sft_without_finish_reason_is_unchecked_not_pass(tmp_path):
    p = write_jsonl(tmp_path / "t.jsonl", [{"instruction": "a", "response": "ok"}])
    assert gd.check_sft_format(p).status == NOT_CHECKED


def test_sft_duplicates_fail_when_many(tmp_path):
    same = "Summarise the main causes of the first world war in five sentences or fewer"
    p = write_jsonl(tmp_path / "t.jsonl", [{"instruction": same, "response": "r"}] * 5)
    assert gd.check_sft_duplicates(p).status == FAIL


# ---- manifest / license ----
def test_manifest_missing_and_incomplete(tmp_path):
    assert gd.check_manifest(str(tmp_path)).status == FAIL
    (tmp_path / gd.MANIFEST_NAME).write_text(json.dumps({"seed": 1}))
    assert gd.check_manifest(str(tmp_path)).status == FAIL
    (tmp_path / gd.MANIFEST_NAME).write_text(json.dumps({"seed": 1, "hyperparameters": {"lr": 1}, "git_commit": "abc123"}))
    assert gd.check_manifest(str(tmp_path)).status == PASS


def test_license_unknown_is_unchecked_and_bad_is_fail(tmp_path):
    assert gd.check_license(str(tmp_path)).status == NOT_CHECKED
    (tmp_path / gd.MANIFEST_NAME).write_text(json.dumps({"teacher_license": "proprietary"}))
    assert gd.check_license(str(tmp_path)).status == FAIL


def test_eval_size_gate():
    assert gd.check_eval_size(2).status == FAIL
    assert gd.check_eval_size(10_000).status == PASS


# ---- capability (pure comparison, no model) ----
def m(correct, n=200, tokens=1000, seconds=10.0, mem=5.0, device="mps", answers=None):
    answers = answers if answers is not None else [f"label{i % 3}" for i in range(n)]
    return {"correct": correct, "n": n, "tokens": tokens, "seconds": seconds, "peak_mem_gb": mem,
            "device": device, "answers": answers}


def status(results, name):
    return next(r.status for r in results if r.name == name)


def test_retention_pass_and_fail():
    assert status(cap.compare(m(100), m(95)), "capability_retention") == PASS
    assert status(cap.compare(m(100), m(80)), "capability_retention") == FAIL


def test_teacher_zero_accuracy_fails_not_passes():
    assert status(cap.compare(m(0), m(0)), "capability_retention") == FAIL


def test_speed_and_memory_gates():
    assert status(cap.compare(m(100), m(100, seconds=20.0)), "speed_vs_teacher") == FAIL
    assert status(cap.compare(m(100), m(100, mem=40.0)), "peak_memory") == FAIL
    assert status(cap.compare(m(100), m(100, mem=0.0)), "peak_memory") == FAIL  # unmeasured must not pass


# ---- report / exit codes ----
def test_verdict_and_exit_codes():
    ok = Report("sft", "c"); ok.add(passed("a"))
    assert ok.exit_code() == 0
    unk = Report("sft", "c"); unk.add(passed("a")); unk.add(unchecked("b", "why"))
    assert unk.verdict == NOT_CHECKED and unk.exit_code() == 2 and unk.exit_code(allow_unchecked=True) == 0
    bad = Report("sft", "c"); bad.add(unchecked("b", "x")); bad.add(failed("c", "boom"))
    assert bad.verdict == FAIL and bad.exit_code(allow_unchecked=True) == 1
    assert Report("sft", "c").verdict == FAIL  # no gates run is not a pass


def test_crashing_gate_is_a_fail():
    def boom():
        raise RuntimeError("x")
    assert run_gate("g", boom).status == FAIL


def test_report_written(tmp_path):
    r = Report("lora", str(tmp_path)); r.add(passed("a"))
    path = r.write(tmp_path)
    assert json.loads(path.read_text())["verdict"] == PASS


def test_asserts_not_load_bearing_under_python_O():
    code = ("from distill.compute.verify.result import Report, failed\n"
            "r = Report('sft','c'); r.add(failed('x','y')); import sys; sys.exit(r.exit_code())")
    assert subprocess.run([sys.executable, "-O", "-c", code]).returncode == 1


# ---- hook ----
def test_hook_skips_without_eval_data(tmp_path):
    from types import SimpleNamespace

    from distill.compute.verify.hook import run_verify_step
    assert run_verify_step(SimpleNamespace(verify_eval_data=None), tmp_path, tmp_path, "t") == NOT_CHECKED


def test_manifest_not_overwritten_by_verify(tmp_path):
    from types import SimpleNamespace

    from distill.compute.training.backends.run_manifest import write_run_manifest
    (tmp_path / gd.MANIFEST_NAME).write_text('{"seed": 7}')
    write_run_manifest(tmp_path, SimpleNamespace(seed=1), "mlx", captured_at="verify-time", overwrite=False)
    assert json.loads((tmp_path / gd.MANIFEST_NAME).read_text()) == {"seed": 7}


# ---- cli: manifest and loss are read from --run-dir ----
def test_run_dir_supplies_manifest_and_loss(tmp_path, monkeypatch):
    from distill.compute.verify import cli
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")  # the model gates below must fail locally, not reach the hub
    run, ckpt = tmp_path / "run", tmp_path / "run" / "_hf_export"
    ckpt.mkdir(parents=True)
    (run / gd.MANIFEST_NAME).write_text(json.dumps({"seed": 1, "hyperparameters": {"temperature": 1.0, "alpha": 0.1},
                                                    "git_commit": "abc", "teacher_license": "apache-2.0"}))
    (run / "trainer_state.json").write_text(json.dumps({"log_history": [{"loss": 2.0}, {"loss": 1.0}]}))
    t, e = write_jsonl(tmp_path / "t.jsonl", [{"instruction": "a b c d e f g"}]), write_jsonl(
        tmp_path / "e.jsonl", [{"prompt": "x y z w v u t", "expected": "x"}])
    args = cli.build_parser().parse_args(["--method", "logits", "--checkpoint", str(ckpt), "--run-dir", str(run),
                                          "--teacher", "none", "--train-data", t, "--eval-data", e])
    names = {g.name: g.status for g in cli.collect(args).gates}
    assert names["run_manifest"] == PASS and names["loss_health"] == PASS and names["teacher_license"] == PASS


# ---- gain over the untrained base, and collapsed output ----
def test_student_that_adds_nothing_over_base_fails():
    res = cap.compare(m(100), m(70), m(75))
    assert status(res, "gain_over_base") == FAIL


def test_student_with_enough_gain_passes():
    assert status(cap.compare(m(100), m(90), m(75)), "gain_over_base") == PASS   # +7.5 points


def test_gain_exactly_at_margin_passes():
    assert status(cap.compare(m(100), m(80), m(70)), "gain_over_base") == PASS   # +5.0 points


def test_no_base_is_unchecked_not_pass():
    assert status(cap.compare(m(100), m(90)), "gain_over_base") == NOT_CHECKED


def test_constant_answer_student_fails_collapse_gate():
    res = cap.compare(m(100), m(66, answers=["positive"] * 200))
    assert status(res, "degenerate_output") == FAIL


def test_collapse_gate_boundary_and_varied_answers():
    ninety = ["positive"] * 180 + ["neutral"] * 20          # exactly 90%
    assert status(cap.compare(m(100), m(100, answers=ninety)), "degenerate_output") == PASS
    over = ["positive"] * 181 + ["neutral"] * 19            # 90.5%
    assert status(cap.compare(m(100), m(100, answers=over)), "degenerate_output") == FAIL
    assert status(cap.compare(m(100), m(100)), "degenerate_output") == PASS


def test_missing_answers_is_unchecked():
    student = m(100); del student["answers"]
    assert status(cap.compare(m(100), student), "degenerate_output") == NOT_CHECKED


def test_base_model_id_sources(tmp_path):
    from argparse import Namespace

    from distill.compute.verify import cli
    run = tmp_path / "run"; run.mkdir()
    (run / gd.MANIFEST_NAME).write_text(json.dumps({"student": "org/student-0.5b"}))
    args = Namespace(base=None, checkpoint=str(run))
    assert cli.base_model_id(args, str(run)) == "org/student-0.5b"
    (run / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "org/adapter-base"}))
    assert cli.base_model_id(args, str(run)) == "org/adapter-base"
    assert cli.base_model_id(Namespace(base="org/explicit", checkpoint=str(run)), str(run)) == "org/explicit"
