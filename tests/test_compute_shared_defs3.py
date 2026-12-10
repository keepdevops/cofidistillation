"""--offline, CoreML quant choices, causal-LM test, KD trainer args and the serve hint are each defined once."""
from __future__ import annotations

import argparse
import ast
import logging

from distill.compute.backend_choices import COREML_QUANT_CHOICES
from distill.compute.orchestration.airgap_catalog import is_causal_lm
from distill.compute.orchestration import export_utils
from distill.compute.training.backends.cli_args import add_kd_args
from distill.infra.cli_common import add_cache_and_offline, add_offline_arg
from distill.infra.paths import project_dir

ROOT = project_dir()
SOURCES = [p for pkg in ("data", "compute", "ui") for p in (ROOT / pkg / "src").rglob("*.py")]


def _calls_with_first_arg(value):
    out = []
    for p in SOURCES:
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument" and n.args \
                    and isinstance(n.args[0], ast.Constant) and n.args[0].value == value:
                out.append((p, n.lineno))
    return out


def test_offline_flag_is_defined_in_one_place():
    offenders = [f"{p.relative_to(ROOT)}:{n}" for p, n in _calls_with_first_arg("--offline") if p.name != "cli_common.py"]
    assert not offenders, "use add_offline_arg():\n  " + "\n  ".join(offenders)


def test_offline_helpers_register_the_same_flag():
    a, b = argparse.ArgumentParser(), argparse.ArgumentParser()
    add_offline_arg(a); add_cache_and_offline(b)
    assert a.parse_args(["--offline"]).offline is True and b.parse_args([]).offline is False
    assert next(x for x in a._actions if x.dest == "offline").help == next(x for x in b._actions if x.dest == "offline").help


def test_coreml_quant_choices_are_not_repeated():
    offenders = [f"{p.relative_to(ROOT)}:{n.lineno}" for p in SOURCES if p.name != "backend_choices.py"
                 for n in ast.walk(ast.parse(p.read_text())) if isinstance(n, (ast.List, ast.Tuple))
                 and [getattr(e, "value", None) for e in n.elts] == COREML_QUANT_CHOICES]
    assert not offenders, offenders


def test_is_causal_lm():
    assert all(is_causal_lm(n) for n in ("Qwen/Qwen2-0.5B", "meta-llama/Llama-3.2-1B", "openai-community/gpt2"))
    assert not any(is_causal_lm(n) for n in ("bert-base-uncased", "FacebookAI/roberta-base"))


def test_kd_args_defaults_follow_cfg():
    from distill.infra.config import cfg
    p = argparse.ArgumentParser(); add_kd_args(p)
    ns = p.parse_args([])
    assert (ns.epochs, ns.kd_temp, ns.eval_steps, ns.learning_rate) == (
        cfg.training.epochs, cfg.training.kd_temperature, cfg.training.eval_steps_mlx, cfg.training.learning_rate)


def test_trainers_do_not_redefine_the_kd_args():
    offenders = []
    for flag in ("--kd_temp", "--eval_steps", "--learning_rate", "--epochs"):
        offenders += [f"{p.relative_to(ROOT)}:{n} {flag}" for p, n in _calls_with_first_arg(flag)
                      if p.name in ("mlx.py", "unsloth.py")]
    assert not offenders, offenders


def test_serve_hint_logs_the_same_line(caplog):
    with caplog.at_level(logging.INFO, logger=export_utils.LOG.name):
        export_utils._log_serve_hint("/bin/llama-server", 8089, "/m/x.gguf")
    assert "Serve with: /bin/llama-server --port 8089 -m /m/x.gguf" in caplog.text
    assert (ROOT / "compute/src/distill/compute/orchestration/export_utils.py").read_text().count('"Serve with:') == 1
