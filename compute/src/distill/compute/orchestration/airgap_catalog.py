"""What the airgap tooling caches: models, datasets and the MLX bundle layout, in one place.

Used by airgap_prepare (staging), setup_airgap, cache_models, cache_datasets and the MLX
local-path lookup, so a model added here is cached, bundled and found offline.
"""
from __future__ import annotations

OPEN_MODELS = [
    "Qwen/Qwen2-0.5B-Instruct",
    "Qwen/Qwen2-1.5B-Instruct",
]
LLAMA_MODELS = [
    "meta-llama/Llama-3.2-1B-Instruct",
    "meta-llama/Llama-3.2-8B-Instruct",
]
BENCH_MODELS = [
    "distilbert-base-uncased",
    "bert-large-uncased",
]

ALPACA_DATASET = "tatsu-lab/alpaca"
WIKITEXT_DATASET = "wikitext"
WIKITEXT_CONFIG = "wikitext-2-raw-v1"
GLUE_SST2 = ("glue", "sst2")

DATASETS: list[tuple[str, str | None]] = [
    (ALPACA_DATASET, None),
    (WIKITEXT_DATASET, WIKITEXT_CONFIG),
    GLUE_SST2,
]

# Folder an MLX-converted copy of each model gets inside the bundle.
MLX_BUNDLE_DIR = "airgap_bundle/mlx_models"
MLX_CONVERT_MAP = {
    "Qwen/Qwen2-1.5B-Instruct": "qwen2-1.5b-instruct",
    "Qwen/Qwen2-0.5B-Instruct": "qwen2-0.5b-instruct",
    "meta-llama/Llama-3.2-8B-Instruct": "llama-3.2-8b-instruct",
    "meta-llama/Llama-3.2-1B-Instruct": "llama-3.2-1b-instruct",
}


# Name fragments of decoder-only models (the rest are encoder / classifier models).
_CAUSAL_LM_HINTS = ("Qwen", "Llama", "llama", "GPT", "gpt")


def is_causal_lm(model_id: str) -> bool:
    """True if the model id looks like a decoder-only LM (cached with AutoModelForCausalLM)."""
    return any(hint in model_id for hint in _CAUSAL_LM_HINTS)


def hub_folder(model_id: str) -> str:
    """Name part of the HF hub cache folder for a model id (``models--<this>``)."""
    return model_id.replace("/", "--")
