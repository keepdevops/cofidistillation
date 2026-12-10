"""Filter bounds, JSONL appends and the turn-based schema names are each defined once."""
from __future__ import annotations

import ast
import json
from pathlib import Path

from distill.data import filter_rules, magpie_filter, pipeline_format
from distill.infra import metrics_io
from distill.infra.paths import project_dir

ROOT = project_dir()
SRCS = [ROOT / p / "src" / "distill" for p in ("data", "compute", "ui")]
BOUNDS = ("MIN_INSTRUCTION_WORDS", "MAX_INSTRUCTION_WORDS", "MIN_RESPONSE_WORDS", "MAX_RESPONSE_WORDS", "MIN_DISTINCT2")


def _py_files():
    return [p for s in SRCS for p in s.rglob("*.py")]


def test_filter_bounds_are_one_object_in_both_modules():
    for name in BOUNDS:
        assert getattr(magpie_filter, name) == getattr(filter_rules, name)
    assigned = [f"{p.name}:{n.lineno}" for p in _py_files() for n in ast.walk(ast.parse(p.read_text()))
                if isinstance(n, ast.Assign) and any(getattr(t, "id", "") in BOUNDS for t in n.targets)]
    assert assigned == [f"filter_rules.py:{n}" for n in range(10, 15)], assigned


def test_append_jsonl_writes_one_line_per_row(tmp_path):
    path = tmp_path / "a" / "log.jsonl"
    metrics_io.append_jsonl(path, {"a": 1}, make_parents=True)
    metrics_io.append_jsonl(path, {"é": "ü"})
    assert [json.loads(line) for line in path.read_text().splitlines()] == [{"a": 1}, {"é": "ü"}]
    assert path.read_text().endswith("\n")


def test_append_jsonl_does_not_create_parents_unless_asked(tmp_path):
    try:
        metrics_io.append_jsonl(tmp_path / "missing" / "x.jsonl", {})
    except OSError:
        return
    raise AssertionError("expected OSError")


def test_no_inline_jsonl_appends():
    # Long-lived handles that stream lines are the only append-mode opens left outside append_jsonl.
    streaming = {"subprocess_runner.py", "temp_logger.py", "magpie.py"}
    offenders = [f"{p.name}:{n.lineno}" for p in _py_files() if p.name != "metrics_io.py"
                 for n in ast.walk(ast.parse(p.read_text()))
                 if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "open" and len(n.args) > 1
                 and getattr(n.args[1], "value", None) == "a" and p.name not in streaming]
    assert not offenders, offenders


def test_turn_schemas_defined_once():
    assert pipeline_format.TURN_SCHEMAS == ("sharegpt", "messages")
    hits = [f"{p.name}:{n.lineno}" for p in _py_files() for n in ast.walk(ast.parse(p.read_text()))
            if isinstance(n, ast.Tuple) and [getattr(e, "value", None) for e in n.elts] == ["sharegpt", "messages"]]
    assert len(hits) == 1 and hits[0].startswith("pipeline_format.py"), hits
