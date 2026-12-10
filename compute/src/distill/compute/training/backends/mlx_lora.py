"""MLX model path resolution and availability check utilities."""
from __future__ import annotations

from distill.compute.orchestration.airgap_catalog import MLX_BUNDLE_DIR, MLX_CONVERT_MAP
from distill.infra.paths import project_dir
import logging
from pathlib import Path

LOG = logging.getLogger(__name__)

_MLX_LOCAL_PATHS: dict[str, str] = {
    model: f"{MLX_BUNDLE_DIR}/{short}" for model, short in MLX_CONVERT_MAP.items()
}


def resolve_mlx_path(model_id: str) -> str:
    """Return local MLX path if pre-converted, otherwise the original HF model ID."""
    rel = _MLX_LOCAL_PATHS.get(model_id)
    if rel:
        for base in (Path.cwd(), project_dir()):
            candidate = base / rel
            if candidate.exists() and any(candidate.iterdir()):
                LOG.info("Using local MLX model: %s", candidate)
                return str(candidate)
    return model_id


def check_mlx() -> bool:
    """Return True if mlx and mlx-lm are importable."""
    try:
        import mlx.core  # noqa: F401
        import mlx_lm  # noqa: F401
        return True
    except ImportError:
        LOG.error(
            "mlx and mlx-lm are required. Install with:\n"
            "  pip install mlx mlx-lm\n"
            "Note: MLX is Apple-only (M1/M2/M3 Silicon)."
        )
        return False
