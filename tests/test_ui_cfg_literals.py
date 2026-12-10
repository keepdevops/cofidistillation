"""UI controls for settings that live in ``cfg`` must read ``cfg``, not carry their own number.

A literal ``value=`` that happens to match today drifts the moment ``cfg`` or a CLI changes
(the launcher once opened on LoRA rank 16 while every CLI used 8). Controls that
deliberately differ, because they configure a different trainer or a different step, are
listed below with the reason.
"""
from __future__ import annotations

import ast
from pathlib import Path

from distill.infra.paths import project_dir

# widget label (lower case) -> the cfg field it normally takes its default from
MANAGED = {
    "epochs": "cfg.training.epochs",
    "learning rate": "cfg.training.learning_rate",
    "lora rank": "cfg.training.lora_r",
    "grad accum": "cfg.training.grad_accumulation",
    "batch size": "cfg.training.batch_size / cfg.eval.batch_size",
    "n samples": "cfg.eval.n_samples",
    "n sequences": "cfg.eval.n_sequences",
    "min response words": "cfg.filter.min_response_words",
    "min distinct-2": "cfg.filter.min_distinct2",
    "generations per prompt": "cfg.training.num_generations",
    "max completion length (tokens)": "cfg.training.max_new_tokens",
    "eval every n steps": "cfg.training.eval_steps / eval_steps_mlx",
    "temperature": "cfg.eval.temperature",
    "max new tokens": "cfg.eval.max_new_tokens",
    "max val samples": "cfg.eval.max_val_samples",
    "max validation samples": "cfg.eval.max_val_samples",
    "max dataset samples": "cfg.training.max_samples",
    "regression threshold %": "cfg.eval.regression_threshold_pct",
    "max regression % vs baseline": "cfg.eval.regression_threshold_pct",
    "pairs to generate (before filtering)": "cfg.datagen.magpie_n",
    "generation batch size": "cfg.datagen.magpie_batch_size",
    "target pairs to generate": "cfg.datagen.synth_n_generate",
    "sampling temperature": "cfg.datagen.synth_temperature",
    "seed examples per prompt": "cfg.datagen.synth_seed_examples",
    "instruction temp": "cfg.datagen.magpie_inst_temp",
    "response temp": "cfg.datagen.magpie_resp_temp",
    "max sequence length": "cfg.training.sft_max_length",
}

# (file, label) -> why this control has its own default
OWN_DEFAULT = {
    ("alignment.py", "epochs"): "ORPO/SimPO/DPO trainers have their own defaults",
    ("alignment.py", "learning rate"): "alignment learning rates are ~100x smaller than KD",
    ("alignment.py", "lora rank"): "matches the ORPO CLI default (--lora-rank 16)",
    ("alignment.py", "grad accum"): "alignment trainers' own default",
    ("alignment.py", "batch size"): "alignment trainers' own default",
    ("tab_expert.py", "epochs"): "expert fine-tuning is a separate trainer",
    ("tab_expert.py", "lora rank"): "expert fine-tuning is a separate trainer",
    ("tab_expert.py", "batch size"): "expert fine-tuning is a separate trainer",
    ("tab_domain.py", "batch size"): "generation batch for domain synthesis, not training",
    ("gradio_ui_tabs.py", "batch size"): "generation batch for synthesis, not training",
    ("tab_domain.py", "min response words"): "per-domain filter presets (code, math, ...) override the general default",
    ("tab_domain.py", "min distinct-2"): "per-domain filter presets (code, math, ...) override the general default",
}


def _literal_widgets():
    for path in (project_dir() / "ui" / "src").rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in ("Slider", "Number")):
                continue
            kw = {k.arg: k.value for k in node.keywords}
            value, label = kw.get("value"), kw.get("label")
            if (isinstance(value, ast.Constant) and isinstance(value.value, (int, float))
                    and isinstance(label, ast.Constant) and isinstance(label.value, str)):
                yield Path(path).name, label.value.lower().strip(), value.value, node.lineno


def test_cfg_managed_controls_do_not_carry_literals():
    offenders = [
        f"{name}:{line}  {label!r} = {value}  (use {MANAGED[label]})"
        for name, label, value, line in _literal_widgets()
        if label in MANAGED and (name, label) not in OWN_DEFAULT
    ]
    assert not offenders, "literal defaults for cfg-managed settings:\n  " + "\n  ".join(offenders)


def test_every_allowance_is_still_needed():
    """Drop an OWN_DEFAULT entry once its control reads cfg or disappears."""
    present = {(name, label) for name, label, _v, _l in _literal_widgets()}
    stale = sorted(set(OWN_DEFAULT) - present)
    assert not stale, f"OWN_DEFAULT entries with no matching literal control: {stale}"
