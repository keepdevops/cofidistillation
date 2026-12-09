"""Model loading and discovery helpers for the distillation dashboard."""
from __future__ import annotations

import logging
import os
from pathlib import Path

from distill.compute.backends.universal_loader import UniversalModelLoader

from .hf_cache import is_hf_model_dir, scan_hf_hub_cache

def select_and_load_model(path, model_state):
    """Load model into model_state using universal loader; return status string.

    path can be a local directory, GGUF file, or a HuggingFace model ID.
    model_state is [loader, backend] where loader is UniversalModelLoader instance.
    """
    import logging
    log = logging.getLogger(__name__)
    if not path or "(no " in path:
        return "Select a model above."

    path = path.strip()

    is_local = os.path.exists(path)
    if is_local:
        path = os.path.abspath(path)
        label = Path(path).name
    else:
        label = path

    try:
        if model_state[0] is None or not isinstance(model_state[0], UniversalModelLoader):
            loader = UniversalModelLoader()
            model_state[0] = loader
        else:
            loader = model_state[0]

        backend = None if is_local else "pytorch"

        success, message = loader.load(path, backend=backend)

        if success:
            info = loader.get_info()
            model_state[1] = info['backend']
            log.info("Loaded model: %s (backend: %s)", label, info['backend'])
            status = f"Loaded: {label}\nBackend: {info['backend']}"
            if 'device' in info:
                status += f"\nDevice: {info['device']}"
            return status
        else:
            log.warning("Model load failed %s: %s", path, message)
            return f"Failed to load '{label}': {message}"

    except Exception as e:
        log.warning("Model load failed %s: %s", path, e)
        return f"Failed to load '{label}': {e}"


def _diversity_metrics(text):
    """Return (distinct_1, distinct_2, max_rep) for a generated text."""
    tokens = text.lower().split()
    if not tokens:
        return 0.0, 0.0, 0
    d1 = len(set(tokens)) / len(tokens)
    bigrams = list(zip(tokens, tokens[1:]))
    d2 = len(set(bigrams)) / len(bigrams) if bigrams else 0.0
    max_run = run = 1
    for i in range(1, len(tokens)):
        run = run + 1 if tokens[i] == tokens[i - 1] else 1
        max_run = max(max_run, run)
    return d1, d2, max_run if len(tokens) > 1 else 0


def _discover_all_models(runs_dir: str) -> list[tuple[str, str]]:
    """Return (display_label, abs_path) for every usable model, deduplicated.

    Sources (in priority order — earlier sources win on label conflicts):
      1. Local trained outputs under runs_dir (up to 3 levels deep)
      2. System HF hub cache  (~/.cache/huggingface/hub  or $HF_HOME/hub)
      3. Project-local hf_cache/  next to runs_dir
    """
    seen_paths: set[str] = set()
    seen_labels: set[str] = set()
    results: list[tuple[str, str]] = []

    def _add(label: str, path: str) -> None:
        """Add (label, path) deduplicating by both path and label."""
        if path in seen_paths or not Path(path).exists():
            return
        if label in seen_labels:
            return
        seen_paths.add(path)
        seen_labels.add(label)
        results.append((label, path))

    root = Path(runs_dir).resolve()
    candidates: list[Path] = []
    try:
        candidates = [root] + [
            d for d in root.rglob("*")
            if d.is_dir() and len(d.relative_to(root).parts) <= 3
        ]
    except PermissionError:
        pass
    candidates.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    for d in candidates:
        if is_hf_model_dir(d):
            try:
                rel = d.relative_to(root)
                label = str(rel) if str(rel) != "." else d.name
            except ValueError:
                label = d.name
            _add(label, str(d))

    hf_home = os.environ.get("HF_HOME") or str(
        Path.home() / ".cache" / "huggingface"
    )
    for label, path in scan_hf_hub_cache(Path(hf_home) / "hub"):
        _add(label, path)

    for local_cache in [
        root / "hf_cache",
        root.parent / "hf_cache",
        root / "scripts" / "hf_cache",
    ]:
        for label, path in scan_hf_hub_cache(local_cache / "hub"):
            _add(label, path)
        for label, path in scan_hf_hub_cache(local_cache):
            _add(label, path)

    return results


