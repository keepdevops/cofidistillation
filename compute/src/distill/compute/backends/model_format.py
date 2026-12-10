#!/usr/bin/env python3
"""
Model format detection for universal loader.
"""

import json
import logging
from pathlib import Path
from distill.infra.artifacts import HF_CONFIG_FILE, MLX_WEIGHTS_FILE, MLX_WEIGHTS_GLOB

LOG = logging.getLogger(__name__)


class ModelFormat:
    """Enum for model formats."""

    PYTORCH = "pytorch"
    MLX = "mlx"
    GGUF = "gguf"
    VLLM = "vllm"
    UNKNOWN = "unknown"


def _is_mlx_quantized(path: Path) -> bool:
    """True for an mlx-lm quantized export: it has a `quantization` key and no HF `quant_method`."""
    try:
        cfg = json.loads((path / HF_CONFIG_FILE).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        LOG.warning(f"Could not read config.json in {path}: {exc}")
        return False
    qcfg = cfg.get("quantization_config")
    return "quantization" in cfg and not (isinstance(qcfg, dict) and "quant_method" in qcfg)


def detect_model_format(model_path: str) -> ModelFormat:
    """
    Detect the model format based on files in the directory.

    Returns:
        ModelFormat enum value
    """
    path = Path(model_path)

    if path.is_file() and path.suffix == ".gguf":
        return ModelFormat.GGUF

    if not path.is_dir():
        LOG.warning(f"Path does not exist or is not a directory: {model_path}")
        return ModelFormat.UNKNOWN

    if list(path.glob("*.gguf")):
        return ModelFormat.GGUF

    if (path / MLX_WEIGHTS_FILE).exists() or list(path.glob(MLX_WEIGHTS_GLOB)):
        if (path / HF_CONFIG_FILE).exists():
            return ModelFormat.MLX
        return ModelFormat.MLX

    has_config = (path / HF_CONFIG_FILE).exists()
    has_weights = (
        list(path.glob("*.safetensors"))
        or list(path.glob("model*.bin"))
        or (path / "pytorch_model.bin").exists()
        or (path / "adapter_model.bin").exists()
    )

    if has_config and has_weights:
        return ModelFormat.MLX if _is_mlx_quantized(path) else ModelFormat.PYTORCH

    return ModelFormat.UNKNOWN
