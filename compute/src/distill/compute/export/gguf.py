#!/usr/bin/env python3
"""Export a trained model directory to GGUF (and Q4_K_M) with llama.cpp.

    python -m distill.compute.export.gguf ./distilled-mlx [--outtype f16] [--llama_dir /opt/llama]

MLX output (weights .npz, no config.json) is converted to an HF folder first. The GGUF files
land in cfg.paths.llama_models_dir. This is what the eval UI's GGUF export button runs.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from distill.infra.config import cfg
from distill.infra.paths import project_dir

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export a model directory to GGUF")
    p.add_argument("model_dir", type=str, help="Training output directory (HF or MLX format)")
    p.add_argument("--outtype", type=str, default="f16", choices=["f16", "bf16", "f32", "q8_0"],
                   help="GGUF type; f16/bf16/f32 are also quantized to Q4_K_M (default: f16)")
    p.add_argument("--llama_dir", type=str, default="",
                   help="llama.cpp root (default: cfg.paths.llama_cpp_root, see LLAMA_CPP_ROOT)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args(argv)
    model_dir = Path(args.model_dir).expanduser()
    if not model_dir.is_dir():
        logger.error("Model directory not found: %s", model_dir)
        return 2
    if args.llama_dir:
        os.environ["LLAMA_CPP_ROOT"] = args.llama_dir
        cfg.reload()
    from distill.compute.orchestration.export_utils import export_gguf
    try:
        export_gguf(model_dir.resolve(), project_dir(), args.outtype)
    except Exception as exc:
        logger.error("GGUF export failed: %s: %s", type(exc).__name__, exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
