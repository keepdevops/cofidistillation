"""Plugin/component registry — the single authoritative catalog of what's available.

Every training backend and export format registers itself here at import time.
Callers read from this registry instead of hard-coding lists of options.

Usage:
    from distill.infra.registry import registry

    # Register (done at module level in each plugin)
    registry.register_backend("mlx", label="MLX (Apple Silicon)")
    registry.register_export_format("gguf", label="GGUF (llama.cpp)", platforms=["cpu","mps","cuda"])

    # Query
    backends = registry.backend_choices()
    formats  = registry.export_format_choices()
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)



@dataclass
class BackendDescriptor:
    key: str
    label: str
    platforms: list[str] = field(default_factory=list)
    requires: list[str] = field(default_factory=list)
    lora_support: bool = True
    qlora_support: bool = False
    description: str = ""


@dataclass
class ExportFormatDescriptor:
    key: str
    label: str
    platforms: list[str] = field(default_factory=list)
    requires: list[str] = field(default_factory=list)
    lora_merge_required: bool = False
    description: str = ""



class ComponentRegistry:
    """Central registry for all pluggable components."""

    def __init__(self) -> None:
        self._backends: dict[str, BackendDescriptor]     = {}
        self._formats:  dict[str, ExportFormatDescriptor] = {}

    def register_backend(
        self, key: str, label: str = "", platforms: list[str] | None = None,
        requires: list[str] | None = None, lora_support: bool = True,
        qlora_support: bool = False, description: str = "",
    ) -> None:
        self._backends[key] = BackendDescriptor(
            key=key, label=label or key.upper(),
            platforms=platforms or [], requires=requires or [],
            lora_support=lora_support, qlora_support=qlora_support,
            description=description,
        )

    def backend_choices(self, platform: str | None = None) -> list[str]:
        """Return backend keys, optionally filtered by platform."""
        keys = list(self._backends.keys())
        if platform:
            keys = [k for k in keys
                    if not self._backends[k].platforms
                    or platform in self._backends[k].platforms]
        return keys

    def backend_dropdown_choices(self) -> list[tuple[str, str]]:
        """Return (label, key) pairs for gr.Dropdown."""
        return [(d.label, d.key) for d in self._backends.values()]

    def backend_descriptor(self, key: str) -> BackendDescriptor | None:
        return self._backends.get(key)

    def register_export_format(
        self, key: str, label: str = "", platforms: list[str] | None = None,
        requires: list[str] | None = None, lora_merge_required: bool = False,
        description: str = "",
    ) -> None:
        self._formats[key] = ExportFormatDescriptor(
            key=key, label=label or key.upper(),
            platforms=platforms or [], requires=requires or [],
            lora_merge_required=lora_merge_required, description=description,
        )

    def export_format_keys(self) -> list[str]:
        return list(self._formats.keys())

    def export_format_choices(self) -> list[str]:
        """Return UI labels for gr.CheckboxGroup."""
        return [d.label for d in self._formats.values()]

    def export_label_to_key(self, label: str) -> str | None:
        for d in self._formats.values():
            if d.label == label:
                return d.key
        return None

    def export_descriptor(self, key: str) -> ExportFormatDescriptor | None:
        return self._formats.get(key)

    def summary(self) -> dict[str, Any]:
        return {
            "backends": len(self._backends),
            "export_formats": len(self._formats),
            "backend_keys": self.backend_choices(),
            "format_keys": self.export_format_keys(),
        }



# Platforms a backend / export format runs on when it is not tied to one (order is the order the UI lists them).
ANY_TRAIN_DEVICE = ["mps", "cuda", "cpu"]
ANY_EXPORT_DEVICE = ["cpu", "mps", "cuda"]

registry = ComponentRegistry()


def _register_defaults() -> None:
    """Register all built-in backends and export formats."""

    _backends = [
        ("mlx",     "MLX (Apple Silicon)",     ["mps"],         [],            True,  True,  "Native Apple Silicon. Fastest on M-series."),
        ("sft",     "SFT (HF Trainer)",        ANY_TRAIN_DEVICE, [],       True,  False, "Standard supervised fine-tuning via HF Trainer."),
        ("minillm", "MiniLLM Distillation",    ANY_TRAIN_DEVICE, [],       True,  False, "Reverse-KL distillation from teacher logits."),
        ("unsloth", "Unsloth (Fast QLoRA)",    ["cuda"],        ["unsloth"],   True,  True,  "2-5× faster LoRA/QLoRA on NVIDIA GPUs."),
        ("forward", "Forward KD",              ANY_TRAIN_DEVICE, [],       True,  False, "Forward KL divergence distillation."),
    ]
    for key, label, platforms, reqs, lora, qlora, desc in _backends:
        registry.register_backend(key, label=label, platforms=platforms,
                                   requires=reqs, lora_support=lora,
                                   qlora_support=qlora, description=desc)

    _formats = [
        ("gguf",        "GGUF (llama.cpp)",     ANY_EXPORT_DEVICE, [],              True,  "Universal GGUF for llama.cpp inference."),
        ("mlx",         "MLX Weights",          ["mps"],              [],              False, "Native MLX format for Apple Silicon."),
        ("coreml",      "CoreML",               ["mps"],              [],              True,  "On-device macOS/iOS inference."),
        ("safetensors", "Safetensors + HF Hub", ANY_EXPORT_DEVICE, ["huggingface-hub"], True, "Standard HF format, push to Hub."),
        ("awq",         "AWQ (4-bit GPU)",      ["cuda"],             ["autoawq"],     True,  "Activation-aware weight quantization."),
        ("gptq",        "GPTQ (4-bit GPU)",     ["cuda"],             ["auto-gptq"],   True,  "Classic 4-bit GPU quantization."),
        ("exl2",        "EXL2 (high-perf GPU)", ["cuda"],             ["exllamav2"],   True,  "Mixed-precision, best single-GPU quality."),
        ("vllm_config", "vLLM Config",          ["cuda"],             [],              False, "vLLM server config + launch script."),
        ("onnx",        "ONNX",                 ANY_EXPORT_DEVICE, ["optimum"],     True,  "Cross-platform / edge deployment."),
    ]
    for key, label, platforms, reqs, merge, desc in _formats:
        registry.register_export_format(key, label=label, platforms=platforms,
                                         requires=reqs, lora_merge_required=merge,
                                         description=desc)


_register_defaults()
