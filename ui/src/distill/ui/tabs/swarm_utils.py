"""Swarm export helper functions — artifact detection and config generation.

Kept separate from swarm_export.py to stay under 300 LOC and allow reuse
from CLI tools without pulling in Gradio.
"""
from __future__ import annotations

import logging
from pathlib import Path
from distill.compute.export.export_matrix import LABEL_TO_KEY
from distill.infra.config import cfg
from typing import Any

logger = logging.getLogger(__name__)

# The labels (and their order) come from the export matrix, which owns the formats.
EXPORT_FORMATS = list(LABEL_TO_KEY)

# Swarm backend and file format per export format key (see LABEL_TO_KEY for the UI labels).
_SWARM_BACKENDS = {
    "gguf":        {"backend": "llama_cpp",   "format": "gguf"},
    "mlx":         {"backend": "mlx",         "format": "mlx_weights"},
    "coreml":      {"backend": "coreml",      "format": "mlpackage"},
    "safetensors": {"backend": "pytorch",     "format": "safetensors"},
    "awq":         {"backend": "awq",         "format": "awq_safetensors"},
    "gptq":        {"backend": "gptq",        "format": "gptq_safetensors"},
    "exl2":        {"backend": "exllama2",    "format": "exl2"},
    "vllm_config": {"backend": "vllm",        "format": "safetensors"},
    "onnx":        {"backend": "onnxruntime", "format": "onnx"},
}

# Quantisation methods the export tabs offer (ui-level names; GGUF/MLX read the q* ones).
QUANT_METHOD_CHOICES = ["q4_k_m", "q5_k_m", "q8_0", "awq-4bit", "gptq-4bit", "exl2-4.0"]

# Formats ticked when an export tab opens.
DEFAULT_EXPORT_FORMATS = ["GGUF (llama.cpp)", "MLX", "Safetensors + HF Hub"]

_SCAN_ROOTS = [
    *([cfg.paths.llama_models_dir] if cfg.paths.llama_models_dir else []),
    Path.home() / "distilled",
    Path.home() / "distill" / "outputs",
    Path.cwd() / "outputs",
]


def _scan_dirs():
    """Each existing scan root and its immediate sub-folders (one folder per run)."""
    for root in _SCAN_ROOTS:
        if root.exists():
            yield root
            yield from (d for d in sorted(root.iterdir()) if d.is_dir())


def detect_artifacts_summary() -> tuple[str, list[str]]:
    """Scan the known output folders for trained model artifacts.

    Returns (markdown_summary, list_of_folders). `detect_artifacts` takes one output folder and returns a dict, so it is
    called per folder; a folder with no model formats is left out.
    """
    from distill.infra.artifact_detector import detect_artifacts

    paths: list[str] = []
    lines = ["| Path | Format | Size |", "|---|---|---|"]
    for d in _scan_dirs():
        info = detect_artifacts(str(d))
        if info.get("error") or not info.get("formats"):
            continue
        paths.append(str(d))
        lines.append(f"| `{d}` | {', '.join(info['formats'])} | {_dir_size_str(str(d))} |")
    if not paths:
        return "_No artifacts found in the standard output folders. Run a training job first._", []
    return "\n".join(lines[:2] + lines[2:52]), paths[:50]


def generate_swarm_config(
    model_path: str,
    formats: list[str],
    system_prompt: str,
    quant_method: str,
    output_dir: str,
) -> dict[str, Any]:
    """Generate a matrix swarm deployment config dict."""
    backends: list[dict] = []

    for fmt in formats:
        key = LABEL_TO_KEY.get(fmt)
        if key not in _SWARM_BACKENDS:
            logger.warning("generate_swarm_config: no swarm backend for format %r — skipped", fmt)
            continue
        entry = _SWARM_BACKENDS[key].copy()
        entry["model_path"] = str(Path(output_dir) / Path(model_path).name)
        entry["quant_method"] = quant_method
        backends.append(entry)

    return {
        "swarm_version": "1.0",
        "model_id": Path(model_path).name,
        "source_path": model_path,
        "system_prompt": system_prompt,
        "quant_method": quant_method,
        "output_dir": output_dir,
        "backends": backends,
        "metadata": {
            "generated_by": "distill.ui.tabs.swarm_export",
            "format_count": len(backends),
        },
    }


def _dir_size_str(path: str) -> str:
    """Return human-readable size of a file or directory."""
    try:
        p = Path(path)
        if p.is_file():
            size = p.stat().st_size
        else:
            size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        for unit in ("B", "KB", "MB", "GB"):
            if size < 1024:
                return f"{size:.0f} {unit}"
            size /= 1024
        return f"{size:.1f} TB"
    except Exception as exc:
        logger.warning("_dir_size_str: %s: %s", type(exc).__name__, exc)
        return "?"
