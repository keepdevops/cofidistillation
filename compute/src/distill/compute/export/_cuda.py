"""CUDA availability probe shared by the GPU-only export backends."""
from __future__ import annotations


def cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()
