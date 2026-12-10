"""The launcher must start with the same settings the trainer CLIs use with no flags.

A run launched from the UI without touching a control should equal the command line with no
options. The launcher sends every setting as an explicit flag, so a drifted default quietly
changes what the UI trains (lora_r 16 vs 8 and ce_alpha 0.2 vs 0.1 once made UI runs train
worse than the CLI).
"""
from __future__ import annotations

import sys

import gradio as gr
import pytest

from distill.ui.launch.tabs.defaults import recipe_defaults
from distill.ui.launch.tabs.tab_configure import build_tab_configure

# (stage, backend) -> trainer module
RECIPES = {
    ("SFT", "PyTorch"): "distill.compute.training.backends.sft",
    ("MiniLLM", "PyTorch"): "distill.compute.training.backends.minillm",
    ("MiniLLM", "MLX"): "distill.compute.training.backends.mlx",
}
SHARED = ("epochs", "batch_size", "grad_acc", "lora_r")
# launcher widget -> trainer flag, for the options that belong to one recipe
OPTIONS = {
    ("SFT", "PyTorch"): {"sft_lr": "learning_rate", "max_new_tokens_sft": "max_new_tokens",
                         "max_length": "max_length", "max_samples": "max_samples"},
    ("MiniLLM", "PyTorch"): {"minillm_lr": "learning_rate", "num_generations": "num_generations",
                             "max_completion_length": "max_new_tokens", "eval_steps": "eval_steps",
                             "max_samples": "max_samples"},
    ("MiniLLM", "MLX"): {"mlx_kd_temp": "kd_temp", "mlx_lr": "learning_rate", "mlx_eval_steps": "eval_steps",
                         "mlx_ce_alpha": "ce_alpha", "mlx_topk": "topk_logits", "mlx_q_bits": "q_bits",
                         "max_samples": "max_samples"},
}


@pytest.fixture(scope="module")
def widgets():
    defaults = {"default_teacher": "t", "default_student": "s", "default_dataset": "d", "default_out": "o"}
    with gr.Blocks():
        return build_tab_configure([], [], [], [], defaults)


def _cli_defaults(module: str, monkeypatch) -> dict:
    import importlib
    monkeypatch.setattr(sys, "argv", ["prog", "--open"])
    return vars(importlib.import_module(module).parse_args())


@pytest.mark.parametrize("recipe", RECIPES)
def test_shared_sliders_match_the_cli(recipe, monkeypatch):
    cli = _cli_defaults(RECIPES[recipe], monkeypatch)
    ui = recipe_defaults(*recipe)
    assert {k: ui[k] for k in SHARED} == {k: cli[k] for k in SHARED}


@pytest.mark.parametrize("recipe", RECIPES)
def test_recipe_options_match_the_cli(recipe, widgets, monkeypatch):
    cli = _cli_defaults(RECIPES[recipe], monkeypatch)
    mismatches = {
        f"{widget} (--{flag})": (widgets[widget].value, cli[flag])
        for widget, flag in OPTIONS[recipe].items()
        if widgets[widget].value != cli[flag]
    }
    assert not mismatches, f"launcher default vs CLI default: {mismatches}"


def test_initial_sliders_are_the_initial_recipe(widgets):
    """The tab opens on MiniLLM + MLX, so its sliders must hold that recipe's values."""
    want = recipe_defaults("MiniLLM", "MLX")
    assert {k: widgets[k].value for k in SHARED} == want
