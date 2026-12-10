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


# --- Configure Backend tab and the orchestration agent -------------------------------------

def test_configure_backend_command_is_accepted_by_the_agent():
    """Every flag in the generated command must exist in the agent's parser."""
    import shlex
    from distill.compute.orchestration.arg_parser import build_arg_parser
    from distill.infra.config import cfg
    from distill.ui.tabs.configure_backend import build_agent_cmd

    cmd = build_agent_cmd("mlx", cfg.models.open_teacher, cfg.models.open_student,
                          3, 0.0002, 4, 4, 512, 16, 32, True, "outputs/x")
    argv = shlex.split(cmd.replace("\\\n", " "))[3:]   # drop: python -m <module>
    ns, unknown = build_arg_parser().parse_known_args(argv)
    assert not unknown, f"flags the agent rejects: {unknown}"
    assert ns.open and ns.lora_r == 16 and ns.grad_acc == 4


def test_agent_defaults_come_from_cfg():
    from distill.compute.orchestration.arg_parser import build_arg_parser, resolve_backend_defaults
    from distill.infra.config import cfg
    ns = resolve_backend_defaults(build_arg_parser().parse_args(["--backend", "mlx"]))
    t = cfg.training
    assert (ns.epochs, ns.max_samples, ns.grad_acc, ns.learning_rate, ns.ce_alpha, ns.lora_r) == \
           (t.epochs, t.max_samples, t.grad_accumulation, t.learning_rate, t.ce_alpha, t.lora_r)


def test_ui_panels_start_from_cfg():
    from distill.infra.config import cfg
    with gr.Blocks():
        from distill.ui.components.lora_config import LoRAPanel
        w = LoRAPanel().render()
    assert (w.rank.value, w.alpha.value) == (cfg.training.lora_r, cfg.training.lora_alpha)


@pytest.mark.parametrize("recipe", RECIPES)
def test_output_folder_default_matches_the_cli(recipe, monkeypatch):
    from distill.ui.launch.tabs.defaults import default_output_dir
    cli = _cli_defaults(RECIPES[recipe], monkeypatch)
    assert default_output_dir(*recipe).rstrip("/").split("/")[-1] == cli["output_dir"].lstrip("./")


def test_eval_clis_match_cfg(monkeypatch):
    """quality / perplexity / benchmarks take their defaults from cfg.eval, which the eval tabs also read."""
    import importlib
    from distill.infra.config import cfg
    want = {
        "distill.compute.eval.quality": {"max_new_tokens": cfg.eval.max_new_tokens, "n_samples": cfg.eval.n_samples},
        "distill.compute.eval.perplexity": {"max_val_samples": cfg.eval.max_val_samples, "max_samples": cfg.training.max_samples},
        "distill.compute.eval.benchmarks": {"threshold": cfg.eval.regression_threshold_pct, "n_sequences": cfg.eval.n_sequences},
    }
    for module, expected in want.items():
        monkeypatch.setattr(sys, "argv", ["prog", "out"])
        ns = vars(importlib.import_module(module).parse_args())
        assert {k: ns[k] for k in expected} == expected, module
