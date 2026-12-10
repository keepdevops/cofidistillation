"""Generation and filtering helpers for synthetic data pipeline."""
from __future__ import annotations

import math

import torch
from transformers import GenerationConfig


def _sampling_config(tokenizer, temperature: float) -> GenerationConfig:
    """Sampling settings both synthetic-data generators use."""
    return GenerationConfig(
        do_sample=True,
        temperature=temperature,
        pad_token_id=tokenizer.eos_token_id,
        repetition_penalty=1.1,
    )


@torch.no_grad()
def generate_text(model, tokenizer, prompt: str, max_new_tokens: int,
                  temperature: float, device) -> str:
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=768)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        generation_config=_sampling_config(tokenizer, temperature),
    )
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


@torch.no_grad()
def batch_generate_texts(model, tokenizer, prompts: list[str], max_new_tokens: int,
                         temperature: float, device) -> list[str]:
    """Generate responses for a batch of prompts in one forward pass."""
    inputs = tokenizer(prompts, return_tensors="pt", truncation=True,
                       max_length=768, padding=True, padding_side="left")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        generation_config=_sampling_config(tokenizer, temperature),
    )
    results = []
    for j, out in enumerate(outputs):
        input_len = inputs["input_ids"][j].shape[0]
        text = tokenizer.decode(out[input_len:], skip_special_tokens=True).strip()
        results.append(text)
    return results


@torch.no_grad()
def compute_perplexity(model, tokenizer, prompt: str, response: str,
                       max_length: int, device) -> float:
    """Compute teacher perplexity on (prompt, response) — loss over response tokens only."""
    full_text = prompt + " " + response
    enc = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=max_length)
    prompt_enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)
    prompt_len = prompt_enc["input_ids"].shape[1]

    input_ids = enc["input_ids"].to(device)
    labels = input_ids.clone()
    labels[:, :prompt_len] = -100
    if (labels != -100).sum() == 0:
        return float("inf")

    out = model(input_ids=input_ids, labels=labels)
    return math.exp(min(out.loss.item(), 20))


def load_seeds(base_dataset: str, max_samples: int, cache_dir: str | None,
               offline: bool) -> list[dict]:
    """Load seed examples from a dataset, extracting instruction + response."""
    from .pipeline import load_dataset_split
    ds = load_dataset_split(base_dataset, max_samples, cache_dir, offline)
    seeds = []
    for row in ds:
        instr = row.get("instruction", row.get("prompt", "")).strip()
        inp = row.get("input", "").strip()
        out = row.get("output", row.get("response", "")).strip()
        if instr and out:
            full_instr = instr + (f"\n\nInput: {inp}" if inp else "")
            seeds.append({"instruction": full_instr, "response": out})
    return seeds


def format_seed_examples(seeds: list[dict], n: int) -> str:
    """Format N random seeds as numbered list for the generation prompt."""
    import random
    chosen = random.sample(seeds, min(n, len(seeds)))
    lines = []
    for i, s in enumerate(chosen, 1):
        instr = s["instruction"].replace("\n", " ").strip()[:200]
        lines.append(f"{i}. {instr}")
    return "\n".join(lines)
