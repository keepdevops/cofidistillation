"""Generation helpers for Magpie self-synthesis: batch generation and JSONL export."""
from __future__ import annotations

import logging
from pathlib import Path

from transformers import GenerationConfig

from distill.infra.metrics_io import iter_jsonl
from .pipeline_format import CHATML_END, chatml_open, chatml_turn

LOG = logging.getLogger(__name__)


def build_instruction_prefix(system_prompt: str) -> str:
    """Prefix ending just before user message — model generates the instruction."""
    return chatml_turn("system", system_prompt) + "\n" + chatml_open("user")


def build_response_prefix(system_prompt: str, instruction: str) -> str:
    """Prefix ending just before assistant response."""
    return (
        chatml_turn("system", system_prompt) + "\n"
        + chatml_turn("user", instruction) + "\n"
        + chatml_open("assistant")
    )


def decode_new_tokens(tokenizer, output_ids, prefix_len: int, im_end_id: int) -> str:
    """Decode tokens generated after prefix_len; truncate at <|im_end|>."""
    new_ids = output_ids[prefix_len:]
    for i, tok in enumerate(new_ids):
        if tok == im_end_id:
            new_ids = new_ids[:i]
            break
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


def generate_batch(model, tokenizer, prompts: list[str],
                   max_new_tokens: int, temperature: float,
                   device, im_end_id: int) -> list[str]:
    """Tokenize prompts (left-padded), generate, decode new tokens only."""
    import torch

    tokenizer.padding_side = "left"
    enc = tokenizer(
        prompts, return_tensors="pt", padding=True, truncation=True, max_length=768,
    ).to(device)

    total_input_len = enc["input_ids"].shape[1]

    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            generation_config=GenerationConfig(
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                repetition_penalty=1.1,
                eos_token_id=[tokenizer.eos_token_id, im_end_id],
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            ),
        )

    return [
        decode_new_tokens(tokenizer, out[i].tolist(), total_input_len, im_end_id)
        for i in range(len(prompts))
    ]


def generate_batch_mlx(mlx_model, mlx_tokenizer, prompts: list[str],
                       max_new_tokens: int, temperature: float,
                       stop_str: str = CHATML_END) -> list[str]:
    """MLX-native generation — 2–4× faster than PyTorch MPS on Apple Silicon."""
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    sampler = make_sampler(temp=temperature)
    results = []
    for prompt in prompts:
        out = generate(
            mlx_model, mlx_tokenizer,
            prompt=prompt,
            max_tokens=max_new_tokens,
            sampler=sampler,
            verbose=False,
        )
        if out.startswith(prompt):
            out = out[len(prompt):]
        if stop_str and stop_str in out:
            out = out[:out.index(stop_str)]
        results.append(out.strip())
    return results


def jsonl_to_hf_dataset(jsonl_path: Path, hf_dir: Path) -> int:
    """Convert a JSONL file to an HF dataset on disk. Returns item count."""
    from datasets import Dataset
    items = list(iter_jsonl(jsonl_path, label="jsonl_to_hf_dataset"))
    if not items:
        return 0
    ds = Dataset.from_list(items)
    hf_dir.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(hf_dir))
    return len(items)
