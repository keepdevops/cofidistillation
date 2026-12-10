"""ChatML turns, conversation turns, domain filter keys and synth filter counters are each defined once."""
from __future__ import annotations

import ast
import json

from distill.data import magpie_filter, pipeline_format as pf, synth
from distill.data.filter_rules import REASON_DISTINCT2
from distill.data.magpie_generate import build_instruction_prefix, build_response_prefix
from distill.infra.paths import project_dir

DATA = project_dir() / "data" / "src" / "distill" / "data"


def _strings(path, needle):
    tree = ast.parse(path.read_text())
    docs = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}
    return [n.lineno for n in ast.walk(tree) if isinstance(n, (ast.Constant, ast.JoinedStr)) and id(n) not in docs
            and needle in (n.value if isinstance(n, ast.Constant) and isinstance(n.value, str) else
                           "".join(v.value for v in n.values if isinstance(v, ast.Constant)) if isinstance(n, ast.JoinedStr) else "")]


def test_chatml_helpers():
    assert pf.chatml_open("user") == "<|im_start|>user\n"
    assert pf.chatml_turn("assistant", "hi") == "<|im_start|>assistant\nhi<|im_end|>"
    assert build_instruction_prefix("S") == "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\n"
    assert build_response_prefix("S", "Q") == "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n"


def test_chatml_markers_are_spelled_only_in_the_helpers():
    offenders = {f.name: _strings(f, "<|im_") for f in DATA.glob("*.py") if f.name != "pipeline_format.py"}
    assert not any(offenders.values()), offenders
    assert len(_strings(DATA / "pipeline_format.py", "<|im_")) == 3  # CHATML_END and the two format strings


def test_sharegpt_and_messages_turns():
    sg = {"conversations": [{"from": "human", "value": " hi "}, {"role": "gpt", "content": "yo"}, {"from": "system", "value": "s"}]}
    assert list(pf._turns(sg, "sharegpt")) == [("user", "hi"), ("assistant", "yo"), ("system", "s")]
    ms = {"messages": [{"role": "human", "content": "x"}, {"role": "user", "content": " y "}]}
    assert list(pf._turns(ms, "messages")) == [("human", "x"), ("user", "y")]
    assert pf._extract_pair(ms) == ("y", "")
    assert pf.format_multiturn_full(sg, max_turns=1) == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nyo<|im_end|>"


def test_role_mapping_is_spelled_once():
    names = [n for n in ast.walk(ast.parse((DATA / "pipeline_format.py").read_text())) if isinstance(n, ast.Constant) and n.value in ("human", "gpt")]
    assert len(names) == 2


def test_domain_filter_configs_follow_the_defaults(tmp_path):
    reg = tmp_path / "reg.json"
    reg.write_text(json.dumps({"a": {"filter": {"min_resp_words": 3, "require_code": True}}, "b": {}}))
    _, cfgs = magpie_filter.load_domain_registry(reg)
    for name, c in cfgs.items():
        assert list(c) == list(magpie_filter._DEFAULT_FILTER_CFG), name
    assert cfgs["a"]["min_resp_words"] == 3 and cfgs["a"]["require_code"] is True
    assert cfgs["b"] == magpie_filter._DEFAULT_FILTER_CFG


def test_synth_filter_keys():
    assert synth.SYNTH_FILTER_KEYS == ("filtered_duplicate", "filtered_ppl_low", "filtered_ppl_high", "filtered_length", "filtered_distinct2")
    assert synth.SYNTH_FILTER_KEYS[-1] == REASON_DISTINCT2
    assert len(_strings(DATA / "synth.py", "filtered_")) == 4  # the REASON_* definitions, nothing else
