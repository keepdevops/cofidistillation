#!/usr/bin/env python3
"""
WikiText-2 perplexity benchmark + optional regression detection.

Evaluates a distilled model on the WikiText-2-raw-v1 test split and
optionally compares against a previous baseline's benchmark_results.json.

Appends {"step": ..., "wikitext2_perplexity": ...} to metrics.jsonl.
Saves benchmark_results.json to model dir.

Usage:
    python -m distill.run_benchmarks ./distilled-minillm
    python -m distill.run_benchmarks ./distilled-minillm --baseline_dir ./previous-run
    python -m distill.run_benchmarks ./distilled-minillm --n_sequences 100 --offline
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

from datasets import load_dataset

from .perplexity import detect_step, last_step_in_jsonl
from .perplexity_utils import append_row_if_new, eval_student_checkpoint, resolve_eval_backend
from .eval_provenance import backend_name, utc_now_iso
from distill.compute.backend_choices import EVAL_BACKENDS
from distill.infra.train_utils import get_device
from distill.infra.cli_common import add_cache_and_offline, apply_offline_env, datasets_cache_dir, model_cache_dir
from distill.compute.orchestration.airgap_catalog import WIKITEXT_CONFIG, WIKITEXT_DATASET
from distill.infra.config import cfg
from distill.infra.artifacts import BENCHMARK_RESULTS_FILE, METRICS_FILE
from distill.infra.logging_setup import setup_logging

setup_logging()
logger = logging.getLogger(__name__)



def parse_args():
    p = argparse.ArgumentParser(description="WikiText-2 benchmark for distilled models")
    p.add_argument("output_dir", type=str, help="Model output dir (results written here)")
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Checkpoint dir to eval (default: output_dir itself)")
    p.add_argument("--student", type=str, default=cfg.models.open_student,
                   help="Base model id (fallback for tokenizer)")
    p.add_argument("--n_sequences", type=int, default=cfg.eval.n_sequences,
                   help="Number of sequences to evaluate (default: 500)")
    p.add_argument("--max_length", type=int, default=cfg.eval.max_length,
                   help="Max token length per sequence (default: 512)")
    p.add_argument("--batch_size", type=int, default=cfg.eval.batch_size, help="Batch size for evaluation (default: 8)")
    p.add_argument("--baseline_dir", type=str, default=None,
                   help="Previous run dir to compare against (regression detection)")
    p.add_argument("--threshold", type=float, default=cfg.eval.regression_threshold_pct,
                   help="Max allowed perplexity regression %% vs baseline (default: 15.0)")
    p.add_argument("--step", type=int, default=None,
                   help="Step number to record (default: auto-detect)")
    add_cache_and_offline(p)
    p.add_argument("--backend", type=str, default="auto", choices=EVAL_BACKENDS,
                   help="Inference backend: gguf (llama.cpp/Metal) > mlx > pytorch for speed (default: auto)")
    return p.parse_args()



def load_wikitext2(n_sequences: int, cache_dir: str | None, offline: bool) -> list[str]:
    """Load WikiText-2 test split, return non-empty text chunks."""
    logger.info("Loading WikiText-2 test split (%d sequences)...", n_sequences)
    ds = load_dataset(WIKITEXT_DATASET, WIKITEXT_CONFIG, split="test",
                      cache_dir=cache_dir)
    texts = [row["text"].strip() for row in ds if row["text"].strip()]
    if n_sequences and n_sequences < len(texts):
        texts = texts[:n_sequences]
    return texts



def load_baseline_result(baseline_dir: str) -> dict | None:
    """Load benchmark_results.json from a previous run."""
    path = Path(baseline_dir) / BENCHMARK_RESULTS_FILE
    if not path.exists():
        logger.error("No benchmark_results.json found in baseline dir: %s", baseline_dir)
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        logger.error("Failed to load baseline results from %s: %s", path, e)
        return None


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    checkpoint_dir = Path(args.checkpoint) if args.checkpoint else output_dir
    jsonl_path = output_dir / METRICS_FILE
    results_path = output_dir / BENCHMARK_RESULTS_FILE

    offline = apply_offline_env(args.offline)

    cache_dir = model_cache_dir(args)
    ds_cache = datasets_cache_dir(args)

    use_gguf, use_mlx = resolve_eval_backend(args.backend, checkpoint_dir)

    backend_label = "GGUF/llama.cpp" if use_gguf else ("MLX" if use_mlx else "PyTorch (device=%s)" % get_device())
    logger.info("Backend: %s", backend_label)

    step = args.step
    if step is None:
        step = detect_step(checkpoint_dir)
    if step is None:
        step = last_step_in_jsonl(jsonl_path)
    logger.info("Recording benchmark at step %d", step)

    texts = load_wikitext2(args.n_sequences, ds_cache, offline)
    logger.info("Evaluating on %d sequences (max_length=%d)...", len(texts), args.max_length)

    logger.info("Loading model from %s", checkpoint_dir)
    loss, _, _ = eval_student_checkpoint(
        checkpoint_dir, texts, use_gguf=use_gguf, use_mlx=use_mlx, student=args.student,
        max_length=args.max_length, batch_size=args.batch_size, cache_dir=cache_dir, offline=offline,
    )

    if loss is None:
        logger.error("Could not compute loss (no tokens)")
        raise SystemExit(1)

    perplexity = math.exp(min(loss, 20))
    logger.info("WikiText-2: loss=%.4f  perplexity=%.2f", loss, perplexity)

    regression_status = "not_checked"
    regression_delta_pct = None
    if args.baseline_dir:
        baseline = load_baseline_result(args.baseline_dir)
        if baseline is None or "wikitext2_perplexity" not in baseline:
            regression_status = "baseline_error"
            if baseline is not None:
                logger.error(
                    "Baseline in %s has no 'wikitext2_perplexity'; regression check not performed",
                    args.baseline_dir,
                )
        else:
            baseline_ppl = baseline["wikitext2_perplexity"]
            delta_pct = (perplexity - baseline_ppl) / baseline_ppl * 100
            regression_delta_pct = round(delta_pct, 2)
            if delta_pct > args.threshold:
                regression_status = "REGRESSION"
                logger.warning(
                    "REGRESSION DETECTED: WikiText-2 perplexity %.2f vs baseline %.2f "
                    "(+%.1f%% > threshold %.1f%%)",
                    perplexity, baseline_ppl, delta_pct, args.threshold,
                )
            else:
                regression_status = "pass"
                logger.info(
                    "Regression check: PASS (%.2f vs baseline %.2f, delta=%+.1f%%)",
                    perplexity, baseline_ppl, delta_pct,
                )

    result = {
        "step": step,
        "wikitext2_perplexity": round(perplexity, 4),
        "wikitext2_loss": round(loss, 6),
        "n_sequences": len(texts),
        "max_length": args.max_length,
        "regression_status": regression_status,
        "regression_delta_pct": regression_delta_pct,
        "baseline_dir": args.baseline_dir,
        "backend": backend_name(use_gguf, use_mlx),
        "dataset": f"{WIKITEXT_DATASET}/{WIKITEXT_CONFIG} (test)",
        "checkpoint": str(checkpoint_dir),
        "timestamp": utc_now_iso(),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(result, f, indent=2)
    logger.info("Benchmark results saved to %s", results_path)

    row = {"step": step, "wikitext2_perplexity": round(perplexity, 4)}
    if append_row_if_new(jsonl_path, row):
        logger.info("Appended wikitext2_perplexity to %s", jsonl_path)

    if regression_status == "REGRESSION":
        raise SystemExit(1)
    if regression_status == "baseline_error":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
