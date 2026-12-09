#!/usr/bin/env python3
"""
Expert distillation pipeline for domain-specific models (tax, legal, medical, etc.)

Stages:
  inspect  — print dataset columns + sample rows as JSON (for Gradio UI)
  remap    — load HF dataset, remap columns → instruction/input/output, save locally
  cot      — generate Chain-of-Thought rationales using a GGUF teacher via llama-server
  distill  — launch run_distillation_agent.py on the generated data

Usage:
  python -m distill.expert_pipeline --mode inspect --dataset nelson-liu/legalbench

  python -m distill.expert_pipeline --mode remap \\
      --dataset Atome-LLM/Tax-Policy-Analysis \\
      --instruction_col question --output_col answer \\
      --output_dir ./domain_data/tax_expert --max_samples 5000

  python -m distill.expert_pipeline --mode cot \\
      --dataset ./domain_data/tax_expert \\
      --teacher /Users/Shared/llama/models/phi-4-Q5_K_M.gguf \\
      --domain tax --n_samples 1000 \\
      --output_dir ./domain_data/tax_cot

  python -m distill.expert_pipeline --mode distill \\
      --dataset ./domain_data/tax_cot \\
      --output_dir ./runs/tax-expert \\
      --backend mlx --open
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from distill.infra.paths import project_dir

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
LOG = logging.getLogger(__name__)

PROJECT_DIR = project_dir()

GGUF_MODEL_DIR = Path("/Users/Shared/llama/models")

from distill.data.expert_domains import DOMAIN_SYSTEM_PROMPTS, DEFAULT_SYSTEM_PROMPT  # noqa: E402
from distill.data.expert_cmds import (  # noqa: F401 — re-exported for callers
    _guess_columns, _load_any_dataset, cmd_inspect, cmd_remap,
)


def cmd_cot(args: argparse.Namespace) -> None:
    """Generate Chain-of-Thought rationales using a GGUF teacher via llama-server."""
    from distill.compute.backends.cpp_utils import LlamaServer

    LOG.info("Loading dataset: %s", args.dataset)
    ds = _load_any_dataset(args.dataset, PROJECT_DIR)
    if hasattr(ds, "keys") and "train" in ds:
        ds = ds["train"]

    n = min(args.n_samples, len(ds))
    LOG.info("Generating CoT for %d samples (teacher: %s)", n, args.teacher)
    ds = ds.select(range(n))

    domain = getattr(args, "domain", None) or "general"
    system_prompt = (
        getattr(args, "system_prompt", None)
        or DOMAIN_SYSTEM_PROMPTS.get(domain, DEFAULT_SYSTEM_PROMPT)
    )
    LOG.info("Domain: %s", domain)

    temperature = getattr(args, "temperature", 0.3)
    max_tokens = getattr(args, "max_tokens", 1024)
    ctx_size = getattr(args, "ctx_size", 8192)
    n_parallel = getattr(args, "n_parallel", 4)
    batch_size = getattr(args, "batch_size", 16)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = output_dir / "cot_data.jsonl"

    def _make_prompt(row: dict) -> str:
        instruction = row.get("instruction", "")
        context = row.get("input", "").strip()
        if context:
            return f"{system_prompt}\n\nContext: {context}\n\nQuestion: {instruction}"
        return f"{system_prompt}\n\nQuestion: {instruction}"

    prompts = [_make_prompt(dict(row)) for row in ds]

    req_timeout = max(120, int(max_tokens * 0.6) + 90)
    LOG.info("Request timeout per completion: %ds  (max_tokens=%d)", req_timeout, max_tokens)

    written = 0
    with LlamaServer(
        gguf_path=args.teacher,
        ctx_size=ctx_size,
        n_parallel=n_parallel,
    ) as srv:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with open(out_jsonl, "w") as jf:
            for batch_start in range(0, len(prompts), batch_size):
                batch_prompts = prompts[batch_start: batch_start + batch_size]
                batch_rows = list(ds.select(range(batch_start, batch_start + len(batch_prompts))))

                with ThreadPoolExecutor(max_workers=n_parallel) as pool:
                    futures = {
                        pool.submit(srv.complete, p, max_tokens, temperature, req_timeout): i
                        for i, p in enumerate(batch_prompts)
                    }
                    from concurrent.futures import as_completed as _ac
                    batch_results: dict[int, str] = {}
                    for fut in _ac(futures):
                        idx = futures[fut]
                        try:
                            batch_results[idx] = fut.result()
                        except Exception as e:
                            LOG.warning("CoT generation failed for sample %d: %s", batch_start + idx, e)
                            batch_results[idx] = ""

                for i, row in enumerate(batch_rows):
                    cot_text = batch_results.get(i, "")
                    if not cot_text.strip():
                        continue
                    entry = {
                        "instruction": row.get("instruction", ""),
                        "input": row.get("input", ""),
                        "output": cot_text.strip(),
                        "original_output": row.get("output", ""),
                        "domain": domain,
                    }
                    jf.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    written += 1

                LOG.info("CoT progress: %d/%d  (written=%d)", batch_start + len(batch_prompts), n, written)

    LOG.info("CoT generation complete: %d samples → %s", written, out_jsonl)

    # Convert JSONL to HF dataset for direct use in distillation
    from datasets import Dataset as HFDataset
    rows = []
    with open(out_jsonl) as f:
        for line in f:
            rows.append(json.loads(line))
    hf_ds = HFDataset.from_list(rows)
    hf_ds.save_to_disk(str(output_dir / "hf_dataset"))
    LOG.info("HF dataset saved → %s/hf_dataset (%d rows)", output_dir, len(hf_ds))


# ── Stage: distill ────────────────────────────────────────────────────────────

def cmd_distill(args: argparse.Namespace) -> None:
    """Launch run_distillation_agent.py on the expert dataset."""
    import subprocess

    cmd = [
        sys.executable, "-m", "distill.run_distillation_agent",
        "--dataset", args.dataset,
        "--output_dir", args.output_dir,
        "--backend", getattr(args, "backend", "mlx"),
        "--epochs", str(getattr(args, "epochs", 3)),
        "--max_samples", str(getattr(args, "max_samples", 3000)),
        "--lora_r", str(getattr(args, "lora_r", 32)),
        "--export", getattr(args, "export", "gguf"),
        "--benchmarks",
        "--log_experiment",
    ]
    # In offline/air-gapped mode, force --open (Qwen2 models in airgap_bundle).
    # Gated models like Llama-3.2-8B require HF auth which is unavailable offline.
    if getattr(args, "open", False) or getattr(args, "offline", False):
        cmd.append("--open")
    if getattr(args, "offline", False):
        cmd.append("--offline")

    LOG.info("Launching distillation: %s", " ".join(cmd))
    result = subprocess.run(cmd, cwd=str(PROJECT_DIR))
    sys.exit(result.returncode)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description="Expert distillation pipeline")
    ap.add_argument("--mode", required=True,
                    choices=["inspect", "remap", "cot", "distill"],
                    help="Pipeline stage to run")
    ap.add_argument("--dataset", type=str, required=True,
                    help="HF dataset ID or local path")
    ap.add_argument("--output_dir", type=str, default="./domain_data/expert")
    ap.add_argument("--max_samples", type=int, default=0,
                    help="Max samples to load (0 = all)")
    # remap
    ap.add_argument("--instruction_col", type=str, default="instruction")
    ap.add_argument("--output_col", type=str, default="output")
    ap.add_argument("--input_col", type=str, default="")
    # cot
    ap.add_argument("--teacher", type=str, default="",
                    help="Path to GGUF teacher model")
    ap.add_argument("--domain", type=str, default="general",
                    choices=list(DOMAIN_SYSTEM_PROMPTS.keys()) + ["general"])
    ap.add_argument("--system_prompt", type=str, default="",
                    help="Override CoT system prompt")
    ap.add_argument("--n_samples", type=int, default=1000,
                    help="Number of CoT samples to generate")
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--ctx_size", type=int, default=8192)
    ap.add_argument("--n_parallel", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=16)
    # distill
    ap.add_argument("--backend", type=str, default="mlx",
                    choices=["mlx", "pytorch", "unsloth"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--export", type=str, default="gguf")
    ap.add_argument("--open", action="store_true")
    ap.add_argument("--offline", action="store_true")

    args = ap.parse_args()

    if args.mode == "inspect":
        cmd_inspect(args, PROJECT_DIR)
    elif args.mode == "remap":
        cmd_remap(args, PROJECT_DIR)
    elif args.mode == "cot":
        cmd_cot(args)
    elif args.mode == "distill":
        cmd_distill(args)


if __name__ == "__main__":
    main()
