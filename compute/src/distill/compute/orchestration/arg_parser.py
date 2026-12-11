"""
Argument parser and logging setup for the autonomous distillation agent.
"""
from __future__ import annotations

import argparse
import logging

from distill.compute.backend_choices import COREML_QUANT_CHOICES, Q_BITS_CHOICES, TRAIN_BACKENDS
from distill.infra.cli_common import add_offline_arg
from distill.infra.config import cfg
from distill.infra.artifacts import EXPERIMENT_LOG_FILE, OUT_TORCH_DIR
from distill.infra import logging_setup


def resolve_backend_defaults(args: argparse.Namespace) -> argparse.Namespace:
    """Fill batch size, gradient accumulation and eval steps the user left unset.

    They default to what the chosen backend's own trainer uses on the command line, so an
    agent run matches running that trainer directly.
    """
    t = cfg.training
    torch = args.backend == "pytorch"
    if args.batch_size is None:
        args.batch_size = t.batch_size if torch else t.batch_size_mlx
    if args.grad_acc is None:
        args.grad_acc = t.grad_accumulation_torch if torch else t.grad_accumulation
    if args.eval_steps is None:
        args.eval_steps = t.eval_steps if torch else t.eval_steps_mlx
    return args


def build_arg_parser() -> argparse.ArgumentParser:
    """Return a fully configured ArgumentParser for the distillation agent."""
    ap = argparse.ArgumentParser(description="Autonomous distillation agent")
    ap.add_argument("--config", type=str, help="JSON config (overrides CLI)")
    ap.add_argument("--output_dir", type=str, default=f"./{OUT_TORCH_DIR}")
    ap.add_argument("--open", action="store_true",
                    help="Use Qwen2 open models (no HF login)")
    add_offline_arg(ap)
    ap.add_argument("--watchdog", action="store_true",
                    help="Enable pause.flag / plateau detection")
    ap.add_argument("--resume", action="store_true",
                    help="Resume from last epoch checkpoint in output_dir (MLX only)")
    ap.add_argument(
        "--backend",
        type=str,
        default="pytorch",
        choices=TRAIN_BACKENDS,
        help="Training backend (default: pytorch — existing behavior unchanged)",
    )
    ap.add_argument(
        "--export",
        type=str,
        default="gguf",
        choices=["gguf", "coreml", "mlx", "all", "none"],
        help="Export format after distillation (default: gguf)",
    )
    ap.add_argument("--export-gguf", action="store_true",
                    help="[legacy] Equivalent to --export gguf")
    ap.add_argument("--outtype", type=str, default="f16",
                    help="GGUF quantization type (f16, q8_0, q4_K_M)")
    ap.add_argument("--q_bits", type=int, default=cfg.training.q_bits, choices=Q_BITS_CHOICES,
                    help="MLX quantization bits (4 or 8)")
    ap.add_argument("--coreml_quantize", type=str, default=None,
                    choices=COREML_QUANT_CHOICES,
                    help="CoreML post-training quantization type")
    ap.add_argument("--dataset", type=str, default=cfg.models.default_dataset,
                    help="HF dataset ID or local path (default: tatsu-lab/alpaca). "
                         "Better options: HuggingFaceH4/no_robots, teknium/OpenHermes-2.5, "
                         "allenai/tulu-3-sft-mixture, Open-Orca/OpenOrca")
    ap.add_argument("--filter", action="store_true",
                    help="Pre-filter dataset with filter_dataset.py before distillation")
    ap.add_argument("--filter_target", type=int, default=cfg.filter.target_samples,
                    help="Keep top-N samples after filtering (default: 10000)")
    ap.add_argument("--filter_min_response_words", type=int, default=cfg.filter.min_response_words,
                    help="Min response word count for filter (default: 30)")
    ap.add_argument("--filter_min_distinct2", type=float, default=cfg.filter.min_distinct2,
                    help="Min distinct-2 score for filter (default: 0.40)")
    ap.add_argument("--filter_jaccard", type=float, default=cfg.filter.max_jaccard,
                    help="Jaccard similarity threshold for near-dedup (default: 0.55)")
    ap.add_argument("--filter_minhash", action="store_true",
                    help="Use MinHash LSH for global dedup in filter (requires datasketch)")
    ap.add_argument("--filter_teacher_score", action="store_true",
                    help="Re-rank filtered candidates by teacher log-probability")
    ap.add_argument("--epochs", type=int, default=cfg.training.epochs)
    ap.add_argument("--max_samples", type=int, default=cfg.training.max_samples)
    ap.add_argument("--batch_size", type=int, default=None,
                    help="Per-device batch size (default: the backend's own: 2 on MLX, 8 on PyTorch)")
    ap.add_argument("--grad_acc", type=int, default=None,
                    help="Gradient accumulation steps (default: the backend's own: 4 on MLX, 8 on PyTorch)")
    ap.add_argument("--learning_rate", type=float, default=cfg.training.learning_rate,
                    help="Learning rate (default: 2e-4)")
    ap.add_argument("--ce_alpha", type=float, default=cfg.training.ce_alpha,
                    help="CE loss weight mixed with KD loss (default: 0.1)")
    ap.add_argument("--multi_turn_ratio", type=float, default=0.0,
                    help="Fraction of samples formatted as multi-turn ChatML (default: 0.0)")
    ap.add_argument("--temperature", type=float, default=cfg.training.kd_temperature,
                    help="KD temperature (default 1.0)")
    ap.add_argument("--lora_r", type=int, default=cfg.training.lora_r,
                    help="LoRA rank (default: 8). Higher ranks increase memory; "
                         "64 risks OOM on MLX with full-vocab logit tensors.")
    ap.add_argument("--eval_steps", type=int, default=None,
                    help="Eval frequency in gradient steps (default: the backend's own: 20 on PyTorch, 50 on MLX)")
    ap.add_argument("--num_generations", type=int, default=cfg.training.num_generations,
                    help="GRPO completions per prompt for pytorch backend "
                         "(default: 4; fewer → frac_reward_zero_std high → no gradient)")
    ap.add_argument("--max_new_tokens", type=int, default=cfg.training.max_new_tokens,
                    help="Max generation length for pytorch backend "
                         "(default: 256; the reward's clipping check follows this value)")
    ap.add_argument("--verbose", "-v", action="store_true")
    ap.add_argument("--skip_eval", action="store_true",
                    help="Skip post-distillation eval steps (run_eval + eval_quality)")
    ap.add_argument("--compare_teacher", action="store_true",
                    help="Include teacher perplexity comparison in eval (loads teacher model)")
    ap.add_argument("--skip_judge", action="store_true",
                    help="Skip LLM-as-judge quality eval (eval_quality --judge)")
    ap.add_argument("--curriculum", action="store_true",
                    help="Run SFT warmup (distill_sft.py) before KD stage (pytorch only)")
    ap.add_argument("--sft_epochs", type=int, default=cfg.training.sft_epochs,
                    help="SFT warmup epochs (default: 1)")
    ap.add_argument("--synthetic_data", action="store_true",
                    help="Generate synthetic data before distillation")
    ap.add_argument("--n_synthetic", type=int, default=cfg.datagen.synth_n_generate,
                    help="Number of synthetic pairs to generate (default: 2000)")
    ap.add_argument("--benchmarks", action="store_true",
                    help="Run WikiText-2 perplexity benchmark after eval")
    ap.add_argument("--baseline_dir", type=str, default=None,
                    help="Previous run dir for regression detection in benchmarks")
    ap.add_argument("--log_experiment", action="store_true", default=True,
                    help="Log run to experiment_log.jsonl (default: on)")
    ap.add_argument("--no_log_experiment", dest="log_experiment", action="store_false",
                    help="Disable experiment logging")
    ap.add_argument("--experiment_log", type=str, default=EXPERIMENT_LOG_FILE,
                    help="Path to experiment log file")
    ap.add_argument("--memory_check", action="store_true",
                    help="Estimate memory usage before starting and warn if near 36GB")
    ap.add_argument("--n_trials", type=int, default=1,
                    help="Run N independent trials; best by eval_perplexity wins (default: 1)")
    ap.add_argument("--teacher_license", "--teacher-license", dest="teacher_license", default="",
                    help="Teacher model license you read off its model card (e.g. apache-2.0); recorded in run_manifest.json")
    ap.add_argument("--verify_eval_data", default=None,
                    help="Eval JSONL (EvalRow schema); runs the definition-of-done verifier on the winning model")
    ap.add_argument("--verify_train_data", default=None,
                    help="Train JSONL checked against the eval set for leakage (default: --dataset)")
    ap.add_argument("--seed", type=int, default=cfg.training.seed,
                    help="Random seed passed to all training scripts (default: 42)")
    ap.add_argument("--auto_name", action="store_true",
                    help="Auto-generate output_dir name from config hash + timestamp")
    return ap


def setup_logging(verbose: bool = False) -> None:
    """Configure root logger level and format."""
    level = logging.DEBUG if verbose else logging.INFO
    logging_setup.setup_logging(level, datefmt=logging_setup.LOG_DATE_FORMAT)
