"""Which attention projections the LoRA adapters attach to, defined once for every trainer."""
from __future__ import annotations

# Query and value only: the small adapter set (alignment trainers, the C++ LoRA bridge).
LORA_QV_MODULES = ["q_proj", "v_proj"]
# All four attention projections: the distillation trainers (minillm, sft, unsloth).
LORA_ATTENTION_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]


def attention_lora_config(r: int):
    """The causal-LM LoRA config minillm and sft train with: all attention projections, alpha = 2r, no dropout."""
    from peft import LoraConfig
    return LoraConfig(
        r=r,
        lora_alpha=r * 2,
        target_modules=LORA_ATTENTION_MODULES,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
