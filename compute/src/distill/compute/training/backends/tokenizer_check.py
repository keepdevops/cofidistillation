"""Reload a tokenizer right after it is saved, so an unloadable one fails at save time.

A tokenizer_config.json written by a different transformers release can be unreadable by the
one that loads it later (``extra_special_tokens`` as a list vs a dict). Found at save time that
is a loud error in the training log; found later it surfaces as a crash in verify or serving.
"""
from __future__ import annotations

import logging
from pathlib import Path

LOG = logging.getLogger(__name__)

TOKENIZER_CONFIG = "tokenizer_config.json"


def assert_tokenizer_loads(directory) -> None:
    """Raise RuntimeError if the tokenizer saved in ``directory`` cannot be loaded back."""
    from transformers import AutoTokenizer

    folder = Path(directory)
    if not (folder / TOKENIZER_CONFIG).exists():
        LOG.warning("no %s in %s; nothing to reload-check", TOKENIZER_CONFIG, folder)
        return
    try:
        AutoTokenizer.from_pretrained(str(folder))
    except Exception as exc:  # noqa: BLE001 - any load failure means the saved tokenizer is unusable
        LOG.error("saved tokenizer in %s does not reload: %s", folder, exc, exc_info=True)
        raise RuntimeError(f"tokenizer saved to {folder} cannot be loaded back: {type(exc).__name__}: {exc}") from exc
    LOG.info("tokenizer in %s reloads cleanly", folder)
