"""Eval/alignment/torch-trainer CLI arguments, dataset loading, q_bits and the GLUE pair are each defined once."""
from __future__ import annotations

import argparse
import ast
from pathlib import Path
from types import SimpleNamespace

from distill.compute.backend_choices import Q_BITS_CHOICES
from distill.compute.eval import cli as eval_cli
from distill.compute.orchestration import airgap_catalog, cache_datasets
from distill.compute.training.backends import cli_args
from distill.compute.training.backends.alignment_common import add_alignment_args
from distill.data import pipeline
from distill.infra.config import cfg
from distill.infra.paths import project_dir

ROOT = project_dir()
SRC = ROOT / "compute" / "src" / "distill" / "compute"


def _defs(path, flag):
    return [n.lineno for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.Call)
            and getattr(n.func, "attr", "") == "add_argument" and n.args and getattr(n.args[0], "value", None) == flag]


def _parser(*adders):
    p = argparse.ArgumentParser()
    for add in adders:
        add(p)
    return p


def test_eval_helpers_set_the_same_defaults():
    ns = _parser(eval_cli.add_eval_data_args, eval_cli.add_eval_batch_arg, eval_cli.add_eval_backend_arg).parse_args([])
    assert (ns.dataset, ns.max_samples, ns.val_size) == (cfg.models.default_dataset, cfg.training.max_samples, cfg.eval.val_size)
    assert (ns.batch_size, ns.backend) == (cfg.eval.batch_size, "auto")


def test_resolve_checkpoint_dir():
    out = Path("/o")
    assert eval_cli.resolve_checkpoint_dir(SimpleNamespace(checkpoint=None), out) == out
    assert eval_cli.resolve_checkpoint_dir(SimpleNamespace(checkpoint="/c"), out) == Path("/c")


def test_eval_clis_do_not_redefine_the_shared_arguments():
    offenders = []
    for name in ("perplexity.py", "benchmarks.py", "quality.py"):
        for flag in ("--dataset", "--max_samples", "--val_size", "--batch_size", "--backend"):
            offenders += [f"{name}:{n} {flag}" for n in _defs(SRC / "eval" / name, flag)]
    assert not offenders, offenders


def test_checkpoint_resolution_and_dataset_loading_are_not_inlined():
    for name in ("perplexity.py", "benchmarks.py", "quality.py"):
        assert "if args.checkpoint else" not in (SRC / "eval" / name).read_text(), name
    for rel in ("eval/perplexity.py", "eval/quality.py", "training/backends/minillm.py", "training/backends/sft.py"):
        assert "load_dataset_split(" not in (SRC / rel).read_text(), rel


def test_load_dataset_for_args(monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "load_dataset_split", lambda *a: calls.append(a) or "ds")
    monkeypatch.setattr(pipeline, "datasets_cache_dir", lambda args: "/cache")
    assert pipeline.load_dataset_for_args(SimpleNamespace(dataset="d", max_samples=5), True) == "ds"
    assert calls == [("d", 5, "/cache", True)]


def test_alignment_and_torch_trainer_args():
    ns = _parser(add_alignment_args).parse_args(["--model", "m", "--dataset", "d"])
    assert (ns.model, ns.dataset, ns.epochs, ns.lora_rank) == ("m", "d", 1, 16)
    ns = _parser(cli_args.add_torch_train_args, cli_args.add_epochs_arg).parse_args([])
    assert (ns.batch_size, ns.grad_acc, ns.epochs) == (cfg.training.batch_size, cfg.training.grad_accumulation_torch, cfg.training.epochs)
    offenders = [f"{n}:{x}" for n in ("dpo.py", "orpo.py") for flag in ("--model", "--dataset", "--lora-rank") for x in _defs(SRC / "training/backends" / n, flag)]
    offenders += [f"{n}:{x}" for n in ("minillm.py", "sft.py") for flag in ("--output_dir", "--batch_size", "--grad_acc") for x in _defs(SRC / "training/backends" / n, flag)]
    assert not offenders, offenders


def test_q_bits_choices_and_glue_pair_are_defined_once():
    offenders = [f"{p.relative_to(ROOT)}:{n.lineno}" for p in SRC.rglob("*.py") if p.name != "backend_choices.py"
                 for n in ast.walk(ast.parse(p.read_text())) if isinstance(n, ast.List) and [getattr(e, "value", None) for e in n.elts] == Q_BITS_CHOICES]
    assert not offenders, offenders
    assert airgap_catalog.GLUE_SST2 == ("glue", "sst2") and airgap_catalog.GLUE_SST2 in airgap_catalog.DATASETS
    pairs = [f"{q.relative_to(ROOT)}:{n.lineno}" for q in SRC.rglob("*.py") if q.name != "airgap_catalog.py"
             for n in ast.walk(ast.parse(q.read_text())) if isinstance(n, ast.Tuple) and [getattr(e, "value", None) for e in n.elts] == ["glue", "sst2"]]
    assert not pairs, pairs
