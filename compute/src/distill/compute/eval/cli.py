"""Argument and setup pieces the standalone eval CLIs (perplexity, benchmarks, quality) share."""
from __future__ import annotations

import argparse
from pathlib import Path

from distill.compute.backend_choices import EVAL_BACKENDS
from distill.infra.config import cfg


def add_eval_data_args(p: argparse.ArgumentParser) -> None:
    """--dataset, --max_samples and --val_size for evals that score a held-out split."""
    p.add_argument("--dataset", type=str, default=cfg.models.default_dataset)
    p.add_argument("--max_samples", type=int, default=cfg.training.max_samples)
    p.add_argument("--val_size", type=float, default=cfg.eval.val_size)


def add_eval_batch_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--batch_size", type=int, default=cfg.eval.batch_size, help="Batch size for evaluation (default: 8)")


def add_eval_backend_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--backend", type=str, default="auto", choices=EVAL_BACKENDS,
                   help="Inference backend: gguf (llama.cpp/Metal) > mlx > pytorch for speed (default: auto)")


def resolve_checkpoint_dir(args: argparse.Namespace, output_dir: Path) -> Path:
    """``--checkpoint`` if given, else the output dir itself."""
    return Path(args.checkpoint) if args.checkpoint else output_dir
