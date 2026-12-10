"""The agent must run each trainer with the settings that trainer uses on its own command line."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from distill.compute.orchestration.arg_parser import build_arg_parser, resolve_backend_defaults
from distill.compute.orchestration.cmd_builder import _build_distill_cmd
from distill.infra.config import cfg

TRAINERS = {
    "pytorch": "distill.compute.training.backends.minillm",
    "mlx": "distill.compute.training.backends.mlx",
}
# agent flag -> trainer flag the command builder forwards it as
FORWARDED = ("epochs", "max_samples", "lora_r", "batch_size", "grad_acc", "learning_rate", "eval_steps")


def _agent(backend):
    return resolve_backend_defaults(build_arg_parser().parse_args(["--backend", backend]))


def _trainer(module, monkeypatch):
    import importlib
    monkeypatch.setattr(sys, "argv", ["prog"])
    return vars(importlib.import_module(module).parse_args())


@pytest.mark.parametrize("backend", TRAINERS)
def test_agent_forwards_the_trainers_own_defaults(backend, monkeypatch):
    args = _agent(backend)
    cmd = _build_distill_cmd(args, Path("out"), None, None, 0)
    sent = {cmd[i][2:]: cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i].startswith("--")}
    own = _trainer(TRAINERS[backend], monkeypatch)
    mismatches = {k: (sent[k], str(own[k])) for k in FORWARDED if k in sent and sent[k] != str(own[k])}
    assert not mismatches, f"{backend}: agent sends vs trainer default: {mismatches}"


def test_explicit_values_are_kept():
    args = resolve_backend_defaults(build_arg_parser().parse_args(
        ["--backend", "pytorch", "--batch_size", "3", "--grad_acc", "5", "--eval_steps", "7"]))
    assert (args.batch_size, args.grad_acc, args.eval_steps) == (3, 5, 7)


def test_backend_picks_its_own_defaults():
    t = cfg.training
    assert (_agent("pytorch").batch_size, _agent("pytorch").grad_acc) == (t.batch_size, t.grad_accumulation_torch)
    assert (_agent("mlx").batch_size, _agent("mlx").grad_acc) == (t.batch_size_mlx, t.grad_accumulation)
