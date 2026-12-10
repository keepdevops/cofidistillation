"""LoRA config, validated dataset load, eval model loading, category counts, quant-dir cleanup, open student and pause callback."""
from __future__ import annotations

import argparse
import ast
from types import SimpleNamespace

from distill.compute.eval import hf_generate
from distill.compute.eval.quality_metrics import count_categories
from distill.compute.lora_targets import LORA_ATTENTION_MODULES, attention_lora_config
from distill.compute.orchestration.cmd_builder import add_open_student
from distill.compute.training.backends import cli_args
from distill.data import pipeline
from distill.infra.config import cfg
from distill.infra.paths import project_dir, remove_existing_quant_dir

SRC = project_dir() / "compute" / "src" / "distill" / "compute"


def _calls(name=None):
    for p in SRC.rglob("*.py"):
        src = p.read_text()
        for n in ast.walk(ast.parse(src)):
            if isinstance(n, ast.Call):
                fn = getattr(n.func, "attr", None) or getattr(n.func, "id", "")
                if name is None or fn == name:
                    yield p, n


def test_attention_lora_config():
    c = attention_lora_config(8)
    assert (c.r, c.lora_alpha, c.lora_dropout, c.bias, str(c.task_type)) == (8, 16, 0.0, "none", "CAUSAL_LM")
    assert set(c.target_modules) == set(LORA_ATTENTION_MODULES)
    offenders = [f"{p.name}:{n.lineno}" for p, n in _calls("LoraConfig") if p.name != "lora_targets.py"
                 and any(getattr(k.value, "id", "") == "LORA_ATTENTION_MODULES" for k in n.keywords)]
    assert not offenders, offenders


def test_load_validated_dataset(monkeypatch):
    seen = []
    monkeypatch.setattr(pipeline, "load_dataset_for_args", lambda a, o: seen.append(("load", o)) or "ds")
    monkeypatch.setattr(pipeline, "validate_dataset_schema", lambda d, name, logger=None: seen.append(("check", d, name, logger)))
    assert pipeline.load_validated_dataset(SimpleNamespace(dataset="n"), True, "L") == "ds"
    assert seen == [("load", True), ("check", "ds", "n", "L")]
    # unsloth reads its cache from the environment only, so it keeps its own load + check
    offenders = [f"{p.name}:{n.lineno}" for p, n in _calls("validate_dataset_schema") if p.name != "unsloth.py"]
    assert not offenders, offenders


def test_load_eval_model_is_the_only_fp16_loader(monkeypatch):
    offenders = [f"{p.name}:{n.lineno}" for p, n in _calls("from_pretrained") if p.parent.name == "eval"
                 and any(k.arg == "torch_dtype" and getattr(k.value, "attr", "") == "float16" for k in n.keywords)
                 and p.name != "hf_generate.py"]
    assert not offenders, offenders
    assert callable(hf_generate.load_eval_model)


def test_count_categories_and_single_definition():
    assert count_categories(["a", "b", "a"]) == {"a": 2, "b": 1}
    offenders = [f"{p.name}:{n.lineno}" for p in SRC.rglob("*.py") if p.name != "quality_metrics.py"
                 for n in ast.walk(ast.parse(p.read_text())) if isinstance(n, ast.DictComp)
                 and "attr='count'" in ast.dump(n.value) and "categories" in ast.dump(n.value)]
    assert not offenders, offenders


def test_remove_existing_quant_dir(tmp_path):
    d = tmp_path / "q"
    (d / "sub").mkdir(parents=True)
    remove_existing_quant_dir(d)
    assert not d.exists()
    remove_existing_quant_dir(d)  # missing folder is fine
    offenders = [f"{p.name}:{n.lineno}" for p, n in _calls("rmtree")]
    assert not offenders, offenders


def test_add_open_student():
    cmd = ["x"]
    add_open_student(cmd, SimpleNamespace(open=False))
    assert cmd == ["x"]
    add_open_student(cmd, SimpleNamespace(open=True))
    assert cmd == ["x", "--student", cfg.models.open_student]
    sites = [f"{p.name}:{n.lineno}" for p in SRC.rglob("*.py") for n in ast.walk(ast.parse(p.read_text()))
             if isinstance(n, ast.List) and [getattr(e, "value", None) for e in n.elts][:1] == ["--student"]
             and any("open_student" in ast.dump(e) for e in n.elts)]
    assert sites == [f"cmd_builder.py:{sites[0].split(':')[1]}"], sites


def test_add_pause_callback(monkeypatch):
    got = []
    cli_args.add_pause_callback(got, argparse.Namespace(watchdog=False, output_dir="o"))
    assert got == []
    cli_args.add_pause_callback(got, argparse.Namespace(watchdog=True, output_dir="o"))
    cli_args.add_pause_callback(got, argparse.Namespace(watchdog=True, output_dir="o"), "other")
    assert [type(c).__name__ for c in got] == ["PauseFlagCallback"] * 2
    assert str(got[0].output_dir) == "o" and str(got[1].output_dir) == "other"
    offenders = [f"{p.name}:{n.lineno}" for p, n in _calls("PauseFlagCallback") if p.name != "cli_args.py"]
    assert not offenders, offenders
