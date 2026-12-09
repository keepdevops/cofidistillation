"""Standalone utilities for MiniLLM distillation."""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Fallback clipping threshold when the trainer does not pass completion_ids.
# 3.125 chars/token reproduces the original calibration (256 tokens -> 800 chars)
# and, unlike a fixed constant, scales with --max_new_tokens.
_CHARS_PER_TOKEN = 3.125
_MAX_NATURAL_CHARS = int(256 * _CHARS_PER_TOKEN)  # 800; kept for callers/back-compat


def natural_char_limit(max_new_tokens: int) -> int:
    """Character count above which a completion is presumed clipped."""
    return int(max_new_tokens * _CHARS_PER_TOKEN)


def make_response_quality_reward(max_new_tokens: int, eos_token_ids=()):
    """
    Build the instruction-following reward for a given completion budget.

    Provides variance within GRPO completion groups so the advantage signal is
    non-zero even without an external verifier:
      -1.0  mode collapse (empty / near-empty response)
      -0.5  over-generation (completion hit max_new_tokens without terminating)
      +0.5  natural termination with reasonable content

    Clipping is detected from completion_ids (exact: length >= max_new_tokens)
    when TRL supplies them, else from a character count scaled to max_new_tokens.
    The old fixed 800-char threshold was calibrated for 256 tokens and was wrong
    for any other --max_new_tokens.
    """
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    char_limit = natural_char_limit(max_new_tokens)
    eos_ids = {i for i in eos_token_ids if i is not None}

    def response_quality_reward(completions: list, completion_ids=None, **kwargs) -> list:
        if completion_ids is not None and len(completion_ids) != len(completions):
            raise ValueError(
                f"completion_ids ({len(completion_ids)}) and completions "
                f"({len(completions)}) differ in length"
            )
        rewards = []
        for i, completion in enumerate(completions):
            if isinstance(completion, list):  # conversational format: list[dict]
                text = " ".join(m.get("content", "") for m in completion if isinstance(m, dict))
            else:
                text = completion
            text = text.strip()
            if len(text) < 10:
                rewards.append(-1.0)
                continue
            if completion_ids is not None:
                ids = completion_ids[i]
                ended = bool(ids) and ids[-1] in eos_ids
                clipped = len(ids) >= max_new_tokens and not ended
            else:
                clipped = len(text) > char_limit
            rewards.append(-0.5 if clipped else 0.5)
        return rewards

    return response_quality_reward


# Default instance (256-token budget) for callers that import it directly.
response_quality_reward = make_response_quality_reward(256)


def check_rl_args(num_generations: int, beta: float) -> None:
    """Validate/warn on settings that previously degraded the distilled model."""
    if beta < 0:
        raise ValueError(f"--beta must be >= 0, got {beta}")
    if num_generations < 4:
        logger.warning(
            "num_generations=%d: with a 3-level reward most groups have zero reward variance "
            "(75-84%% in a previous run), so the reward gives little learning signal; use >= 4",
            num_generations,
        )
    if beta == 0.0:
        logger.warning("beta=0.0: no KL anchor to the reference model; the policy can drift freely")


def detect_attn_impl() -> str:
    """Return the best available attention implementation for the current environment."""
    import torch
    try:
        import flash_attn  # noqa: F401
        print("✓ Flash Attention 2 detected, enabling (2-3x speedup)")
        return "flash_attention_2"
    except ImportError:
        print("Flash Attention 2 not available (CUDA only). Install for 2-3x speedup:")
        print("  pip install flash-attn --no-build-isolation")

    if hasattr(torch.nn.functional, "scaled_dot_product_attention"):
        print("✓ Using SDPA attention (fused kernel, faster than eager on MPS)")
        return "sdpa"

    return "eager"
