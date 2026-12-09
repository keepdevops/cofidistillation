"""Greedy single-prompt generation from a HuggingFace model, shared by the eval suites."""
from __future__ import annotations

from typing import Any


def generate_greedy(model: Any, tokenizer: Any, prompt: str, max_new: int) -> str:
    """Return the greedy completion of prompt, without the prompt tokens."""
    import torch
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        ids = model.generate(
            **inputs,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
