"""Sampling config and the filter/Magpie counter keys are each defined once."""
from __future__ import annotations

import ast
from types import SimpleNamespace

from distill.data import filter as flt, magpie, synth_helpers
from distill.infra.paths import project_dir

DATA = project_dir() / "data" / "src" / "distill" / "data"


def _strings(path):
    return [n.value for n in ast.walk(ast.parse((DATA / path).read_text()))
            if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def test_sampling_config_values():
    c = synth_helpers._sampling_config(SimpleNamespace(eos_token_id=7), 0.4)
    assert (c.do_sample, c.temperature, c.pad_token_id, c.repetition_penalty) == (True, 0.4, 7, 1.1)
    calls = [n for n in ast.walk(ast.parse((DATA / "synth_helpers.py").read_text()))
             if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "GenerationConfig"]
    assert len(calls) == 1


def test_filter_keys_spelled_once():
    assert (flt.STAT_DEDUP, flt.TEACHER_NLL_KEY) == ("filtered_dedup", "_teacher_nll")
    strings = _strings("filter.py")
    assert strings.count("filtered_dedup") == 1 and strings.count("_teacher_nll") == 1


def test_magpie_keys_spelled_once():
    assert (magpie.STAT_EMPTY_INSTR, magpie.STAT_EMPTY_RESP, magpie.STAT_FILTERED) == ("empty_instr", "empty_resp", "filtered")
    strings = _strings("magpie.py")
    for key in ("empty_instr", "empty_resp"):
        assert strings.count(key) == 1, key
    # "filtered" is also the name of an output folder, so check the counter subscripts instead
    subs = [n.lineno for n in ast.walk(ast.parse((DATA / "magpie.py").read_text()))
            if isinstance(n, ast.Subscript) and getattr(n.value, "id", "") == "stats" and getattr(n.slice, "value", None) is not None]
    assert not subs, subs
