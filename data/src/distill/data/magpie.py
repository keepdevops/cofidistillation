#!/usr/bin/env python3
"""
Magpie-style self-synthesis: auto-generate (instruction, response) pairs
from distill.infra.paths import project_dir
from a teacher model by conditioning on the chat-template user-turn prefix.

Reference: "Magpie: Alignment Data Synthesis from Scratch by Conditioning
LLMs on Their Instruction-Following Demonstrations" (Xu et al., 2024)

Usage:
    python -m distill.data.magpie --n 10000 --output_dir ./magpie_data
    python -m distill.data.magpie --n 20000 --output_dir ./magpie_data --filter --target 8000
    python -m distill.data.magpie --n 5000 --output_dir ./magpie_data --offline
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
LOG = logging.getLogger(__name__)

from .magpie_filter import (  # noqa: E402
    SYSTEM_PROMPTS, _DEFAULT_DOMAINS_FILE, load_domain_registry, passes_filter,
    _DEFAULT_FILTER_CFG,
)
from .magpie_generate import (  # noqa: E402
    build_instruction_prefix, build_response_prefix,
    generate_batch, generate_batch_mlx, jsonl_to_hf_dataset,
)


def parse_args():
    p = argparse.ArgumentParser(description="Magpie self-synthesis for distillation")
    p.add_argument("--teacher", type=str, default="Qwen/Qwen2-1.5B-Instruct")
    p.add_argument("--domain", type=str, default="general")
    p.add_argument("--domains_file", type=str, default=_DEFAULT_DOMAINS_FILE)
    p.add_argument("--n", type=int, default=10000,
                   help="Number of pairs to GENERATE before filtering (default: 10000)")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--backend", type=str, default="auto",
                   choices=["auto", "mlx", "mps", "cuda", "cpu"])
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_instruction_tokens", type=int, default=150)
    p.add_argument("--max_response_tokens", type=int, default=512)
    p.add_argument("--inst_temp", type=float, default=0.9)
    p.add_argument("--resp_temp", type=float, default=0.7)
    p.add_argument("--filter", action="store_true",
                   help="Run filter_dataset.py on the output (dedup + optional teacher NLL)")
    p.add_argument("--target", type=int, default=None)
    p.add_argument("--teacher_score", action="store_true")
    p.add_argument("--save_every", type=int, default=200)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--cache_dir", type=str, default=None)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()

    import random as _random
    _random.seed(args.seed)

    import torch
    torch.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "magpie_raw.jsonl"
    hf_dir     = output_dir / "hf_dataset"

    offline = args.offline or os.environ.get("HF_HUB_OFFLINE") == "1"
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    cache_dir = os.environ.get("HF_HOME") or args.cache_dir

    # ── Resolve backend ───────────────────────────────────────────────────────
    backend = args.backend
    if backend == "auto":
        try:
            import mlx.core  # noqa: F401
            from mlx_lm import load as _mlx_load_check  # noqa: F401
            backend = "mlx"
        except ImportError:
            if torch.backends.mps.is_available():
                backend = "mps"
            elif torch.cuda.is_available():
                backend = "cuda"
            else:
                backend = "cpu"
    LOG.info("Backend: %s", backend)

    # ── Load teacher ─────────────────────────────────────────────────────────
    LOG.info("Loading teacher: %s", args.teacher)

    if backend == "mlx":
        from mlx_lm import load as mlx_load
        mlx_model, mlx_tokenizer = mlx_load(args.teacher)
        tokenizer = getattr(mlx_tokenizer, "_tokenizer", mlx_tokenizer)
        if getattr(tokenizer, "pad_token_id", None) is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        device = None
        im_end_id = None

        def _generate(prompts, max_new_tokens, temperature):
            return generate_batch_mlx(mlx_model, mlx_tokenizer, prompts,
                                      max_new_tokens, temperature)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if backend == "mps":
            device = torch.device("mps")
        elif backend == "cuda":
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

        tokenizer = AutoTokenizer.from_pretrained(
            args.teacher, cache_dir=cache_dir, local_files_only=offline,
        )
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        model = AutoModelForCausalLM.from_pretrained(
            args.teacher, torch_dtype=torch.float16, device_map="auto",
            cache_dir=cache_dir, local_files_only=offline,
        )
        model.eval()

        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if im_end_id == tokenizer.unk_token_id:
            im_end_id = tokenizer.eos_token_id
            LOG.warning("Model does not use <|im_end|> — stop token set to eos_token_id")

        def _generate(prompts, max_new_tokens, temperature):
            return generate_batch(model, tokenizer, prompts, max_new_tokens,
                                  temperature, device, im_end_id)

    # ── Load domain registry ──────────────────────────────────────────────────
    prompt_pools, filter_configs = load_domain_registry(Path(args.domains_file))

    domain = args.domain
    if domain not in prompt_pools:
        available = sorted(prompt_pools.keys())
        LOG.warning("Domain '%s' not found in registry. Available: %s. Falling back to 'general'.",
                    domain, available)
        domain = "general" if "general" in prompt_pools else available[0]

    prompt_pool = prompt_pools[domain]
    filter_cfg  = filter_configs.get(domain, _DEFAULT_FILTER_CFG)
    LOG.info("Domain: %s  |  system prompt pool size: %d", domain, len(prompt_pool))

    # ── Resume: count already-generated examples ─────────────────────────────
    n_already = 0
    if args.resume and jsonl_path.exists():
        with open(jsonl_path) as f:
            n_already = sum(1 for line in f if line.strip())
        LOG.info("Resuming: found %d existing examples, generating %d more",
                 n_already, max(0, args.n - n_already))
    n_to_generate = max(0, args.n - n_already)

    if n_to_generate == 0:
        LOG.info("Already have %d examples (--n %d). Skipping generation.", n_already, args.n)
    else:
        # ── Generation loop ──────────────────────────────────────────────────
        n_generated = 0
        n_kept      = n_already
        stats = {"empty_instr": 0, "empty_resp": 0, "filtered": 0}

        with open(jsonl_path, "a", buffering=1) as fout:
            sys_cycle = 0
            while n_generated < n_to_generate:
                batch = min(args.batch_size, n_to_generate - n_generated)

                sys_prompts = [
                    prompt_pool[(sys_cycle + i) % len(prompt_pool)]
                    for i in range(batch)
                ]
                sys_cycle = (sys_cycle + batch) % len(prompt_pool)

                inst_prefixes = [build_instruction_prefix(sp) for sp in sys_prompts]
                try:
                    instructions = _generate(
                        inst_prefixes,
                        max_new_tokens=args.max_instruction_tokens,
                        temperature=args.inst_temp,
                    )
                except Exception as e:
                    LOG.warning("Instruction batch failed: %s", e)
                    n_generated += batch
                    continue

                valid = [(sp, instr) for sp, instr in zip(sys_prompts, instructions) if instr]
                stats["empty_instr"] += batch - len(valid)

                if not valid:
                    n_generated += batch
                    continue

                valid_sys, valid_instr = zip(*valid)

                resp_prefixes = [
                    build_response_prefix(sp, instr)
                    for sp, instr in zip(valid_sys, valid_instr)
                ]
                try:
                    responses = _generate(
                        resp_prefixes,
                        max_new_tokens=args.max_response_tokens,
                        temperature=args.resp_temp,
                    )
                except Exception as e:
                    LOG.warning("Response batch failed: %s", e)
                    n_generated += batch
                    continue

                for instr, resp in zip(valid_instr, responses):
                    if not resp:
                        stats["empty_resp"] += 1
                        continue
                    if not passes_filter(instr, resp, filter_cfg):
                        stats["filtered"] += 1
                        continue
                    fout.write(json.dumps({"instruction": instr, "input": "", "output": resp, "domain": domain}))
                    fout.write("\n")
                    n_kept += 1

                n_generated += batch

                if n_generated % args.save_every == 0 or n_generated >= n_to_generate:
                    pass_rate = (n_kept - n_already) / max(n_generated, 1) * 100
                    LOG.info(
                        "Progress: generated=%d/%d  kept=%d  pass_rate=%.1f%%  "
                        "(empty_instr=%d empty_resp=%d filtered=%d)",
                        n_generated, n_to_generate, n_kept, pass_rate,
                        stats["empty_instr"], stats["empty_resp"], stats["filtered"],
                    )
                    fout.flush()

        LOG.info("Generation complete: %d generated, %d kept (%.1f%% pass rate)",
                 n_generated, n_kept - n_already,
                 (n_kept - n_already) / max(n_generated, 1) * 100)

    # ── Build HF dataset from JSONL ──────────────────────────────────────────
    n_total = jsonl_to_hf_dataset(jsonl_path, hf_dir)
    LOG.info("HF dataset saved: %s  (%d examples)", hf_dir, n_total)

    # ── Optional: deep filter ────────────────────────────────────────────────
    if args.filter:
        filtered_dir = output_dir / "filtered"
        filter_cmd = [
            sys.executable, "-m", "distill.data.filter",
            "--dataset", str(hf_dir),
            "--output_dir", str(filtered_dir),
            "--minhash",
        ]
        if args.target:
            filter_cmd += ["--target", str(args.target)]
        if args.teacher_score:
            filter_cmd += ["--teacher_score", "--teacher", args.teacher]
        if args.offline:
            filter_cmd += ["--offline"]

        LOG.info("Running filter_dataset.py → %s", filtered_dir)
        import subprocess
        result = subprocess.run(filter_cmd, cwd=project_dir())
        if result.returncode == 0:
            LOG.info("Filtered dataset saved: %s", filtered_dir)
        else:
            LOG.warning("filter_dataset.py exited with code %d", result.returncode)

    LOG.info(
        "Done [domain=%s]. Use with distillation:\n"
        "  python -m distill.compute.orchestration.agent --dataset %s --backend mlx --open",
        domain,
        hf_dir if not args.filter else output_dir / "filtered",
    )


if __name__ == "__main__":
    main()
