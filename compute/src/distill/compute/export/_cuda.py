"""CUDA availability probe shared by the GPU-only export backends."""
from __future__ import annotations
import logging

logger = logging.getLogger(__name__)


def cuda_available() -> bool:
    try:
        import torch
    except ImportError as exc:
        logger.info("cuda_available: optional import unavailable: %s", exc)
        return False
    return torch.cuda.is_available()
