"""Which attention projections the LoRA adapters attach to, defined once for every trainer."""
from __future__ import annotations

# Query and value only: the small adapter set (alignment trainers, the C++ LoRA bridge).
LORA_QV_MODULES = ["q_proj", "v_proj"]
# All four attention projections: the distillation trainers (minillm, sft, unsloth).
LORA_ATTENTION_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]
