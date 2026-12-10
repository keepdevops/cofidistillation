"""Device, dtype and memory helpers for Apple Silicon (MPS), with CUDA and CPU fallbacks.

Never loads two models at once: callers ``del`` the first and call ``clear_memory``.
No CUDA-only packages (bitsandbytes, flash-attn, triton) are used anywhere in verify.
"""
from __future__ import annotations

import gc


def pick_device():
    import torch

    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.float16
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.bfloat16
    return torch.device("cpu"), torch.float32


def sync_device(device) -> None:
    import torch

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def clear_memory(device) -> None:
    import torch

    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def memory_gb(device) -> float:
    """Current memory in GB: Metal allocations on MPS, peak allocated on CUDA, RSS on CPU."""
    import psutil
    import torch

    rss = psutil.Process().memory_info().rss / 1024**3
    if device.type == "mps":
        return max(rss, torch.mps.driver_allocated_memory() / 1024**3)
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1024**3
    return rss
