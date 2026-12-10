#!/usr/bin/env python3
"""
Standalone eval: compute cross-entropy loss on the validation split and
append eval_loss + perplexity to {output_dir}/metrics.jsonl.

Usage:
    python -m distill.run_eval ./distilled-minillm
    python -m distill.run_eval ./distilled-minillm --checkpoint ./distilled-minillm/checkpoint-80
    python -m distill.run_eval ./distilled-minillm --step 90
"""

import argparse
import json
import logging
import math
from pathlib import Path

from distill.compute.backend_choices import EVAL_BACKENDS
from distill.infra.cli_common import add_cache_and_offline, apply_offline_env, datasets_cache_dir, model_cache_dir
from distill.data.pipeline import load_dataset_split, split_train_val, format_prompt_full
from ..backends.cpp_utils import find_gguf
from distill.infra.config import cfg
from .perplexity_utils import (  # noqa: F401 — re-exported for callers
    resolve_eval_backend,
    detect_step, last_step_in_jsonl, eval_loss, eval_model_at_path, append_row_if_new,
    eval_student_checkpoint, eval_other_model,
)
from .eval_provenance import backend_name, utc_now_iso, write_json
from distill.infra.artifacts import METRICS_FILE, PERPLEXITY_RESULTS_FILE
from distill.infra.logging_setup import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Standalone eval for distilled model")
    p.add_argument("output_dir", type=str, help="Training output dir (metrics.jsonl written here)")
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Model checkpoint dir to eval (default: output_dir itself)")
    p.add_argument("--student", type=str, default=cfg.models.open_student,
                   help="Base model id (for tokenizer if checkpoint has none)")
    p.add_argument("--dataset", type=str, default=cfg.models.default_dataset)
    p.add_argument("--max_samples", type=int, default=cfg.training.max_samples)
    p.add_argument("--val_size", type=float, default=cfg.eval.val_size)
    p.add_argument("--max_val_samples", type=int, default=cfg.eval.max_val_samples,
                   help="Cap validation samples to keep eval fast")
    p.add_argument("--max_length", type=int, default=cfg.eval.max_length)
    p.add_argument("--batch_size", type=int, default=cfg.eval.batch_size, help="Batch size for evaluation (default: 8)")
    p.add_argument("--step", type=int, default=None,
                   help="Step number to record in metrics.jsonl (default: auto-detect from checkpoint)")
    add_cache_and_offline(p)
    p.add_argument("--backend", type=str, default="auto", choices=EVAL_BACKENDS,
                   help="Inference backend: gguf (llama.cpp/Metal) > mlx > pytorch for speed (default: auto)")
    p.add_argument("--compare_teacher", action="store_true",
                   help="Also eval teacher model and log perplexity gap")
    p.add_argument("--teacher", type=str, default=cfg.models.open_teacher,
                   help="Teacher model id or path (used with --compare_teacher)")
    p.add_argument("--quant_dir", type=str, default=None,
                   help="Path to quantized HF-format model dir to compare against student")
    return p.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    checkpoint_dir = Path(args.checkpoint) if args.checkpoint else output_dir
    jsonl_path = output_dir / METRICS_FILE

    offline = apply_offline_env(args.offline)

    cache_dir = model_cache_dir(args)

    step = args.step
    if step is None:
        step = detect_step(checkpoint_dir)
    if step is None:
        step = last_step_in_jsonl(jsonl_path)
    logger.info("Recording eval at step %d", step)

    use_gguf, use_mlx = resolve_eval_backend(args.backend, checkpoint_dir)

    if not use_gguf and not use_mlx:
        logger.info("Backend: PyTorch")

    logger.info("Loading dataset %s", args.dataset)
    ds_cache = datasets_cache_dir(args)
    dataset = load_dataset_split(args.dataset, args.max_samples, ds_cache, offline)
    dataset = dataset.map(
        lambda ex: {"text": format_prompt_full(ex)},
        remove_columns=dataset.column_names,
    )
    split = split_train_val(dataset, args.val_size)
    val_ds = split["test"]

    if args.max_val_samples and len(val_ds) > args.max_val_samples:
        val_ds = val_ds.select(range(args.max_val_samples))
    logger.info("Validation samples: %d", len(val_ds))
    texts = list(val_ds["text"])

    logger.info("Loading model from %s", checkpoint_dir)
    loss, tokenizer, device = eval_student_checkpoint(
        checkpoint_dir, texts, use_gguf=use_gguf, use_mlx=use_mlx, student=args.student,
        max_length=args.max_length, batch_size=args.batch_size, cache_dir=cache_dir, offline=offline,
    )

    if loss is None:
        logger.error("Could not compute eval loss (no tokens)")
        raise SystemExit(1)

    perplexity = math.exp(min(loss, 20))
    logger.info("step=%d  student: eval_loss=%.4f  perplexity=%.2f", step, loss, perplexity)

    row = {"step": step, "eval_loss": loss, "eval_perplexity": perplexity}

    if args.compare_teacher:
        logger.info("Evaluating teacher: %s", args.teacher)
        t_loss = eval_other_model(
            args.teacher, texts, use_gguf=use_gguf, use_mlx=use_mlx, max_length=args.max_length,
            batch_size=args.batch_size, tokenizer=tokenizer, device=device,
            cache_dir=cache_dir, offline=offline,
        )
        t_ppl = math.exp(min(t_loss, 20))
        gap_pct = (perplexity - t_ppl) / t_ppl * 100
        logger.info("teacher: eval_loss=%.4f  perplexity=%.2f  ppl_gap=+%.1f%%",
                    t_loss, t_ppl, gap_pct)
        row.update({
            "teacher_eval_loss": t_loss,
            "teacher_eval_perplexity": t_ppl,
            "ppl_gap_pct": gap_pct,
        })

    if args.quant_dir:
        qpath = Path(args.quant_dir)
        if qpath.exists():
            logger.info("Evaluating quantized model: %s", qpath)
            q_loss = eval_other_model(
                qpath, texts, use_gguf=use_gguf or find_gguf(str(qpath)) is not None, use_mlx=use_mlx,
                max_length=args.max_length, batch_size=args.batch_size, tokenizer=tokenizer,
                device=device, cache_dir=None, offline=True,
            )
            q_ppl = math.exp(min(q_loss, 20))
            q_gap_pct = (q_ppl - perplexity) / perplexity * 100
            logger.info("quant:  eval_loss=%.4f  perplexity=%.2f  gap_vs_fp16=+%.1f%%",
                        q_loss, q_ppl, q_gap_pct)
            row.update({
                "quant_eval_loss": q_loss,
                "quant_eval_perplexity": q_ppl,
                "quant_ppl_gap_pct": q_gap_pct,
            })
        else:
            logger.warning("--quant_dir not found: %s", args.quant_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    if append_row_if_new(jsonl_path, row):
        logger.info("Appended to %s", jsonl_path)

    results_path = output_dir / PERPLEXITY_RESULTS_FILE
    write_json(results_path, {
        **row,
        "n_samples": len(texts),
        "max_length": args.max_length,
        "backend": backend_name(use_gguf, use_mlx),
        "dataset": args.dataset,
        "val_split_seed": cfg.eval.val_split_seed,
        "checkpoint": str(checkpoint_dir),
        "timestamp": utc_now_iso(),
    })
    logger.info("Latest result saved to %s", results_path)


if __name__ == "__main__":
    main()
