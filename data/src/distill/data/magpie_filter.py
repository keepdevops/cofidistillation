"""Inline quality filter helpers for Magpie self-synthesis."""
from __future__ import annotations

from distill.infra.config import cfg
from distill.infra.paths import project_dir
import json
import logging
from pathlib import Path

from .pipeline import distinct2 as _distinct2, is_refusal, is_noise

LOG = logging.getLogger(__name__)

SYSTEM_PROMPTS = [
    "You are a helpful assistant.",
    "You are an expert software engineer. Help with programming and debugging.",
    "You are a mathematics tutor. Help solve problems step by step.",
    "You are a creative writing coach. Help with stories, poetry, and prose.",
    "You are a science educator. Explain concepts clearly with examples.",
    "You are a data analysis expert. Help with statistics and data interpretation.",
    "You are a language learning tutor. Help with grammar, vocabulary, and usage.",
    "You are a logic and reasoning coach. Help solve puzzles and structured problems.",
    "You are a writing editor. Help improve clarity, style, and argumentation.",
    "You are a curious generalist. Answer factual questions thoughtfully.",
    "You are a research assistant. Summarize and synthesize information.",
    "You are an expert in algorithms and computer science fundamentals.",
    "You are a philosophy discussion partner. Explore ideas rigorously.",
    "You are a practical life-skills advisor. Give concrete, actionable advice.",
    "You are a history and social science educator.",
    "You are a brainstorming partner. Generate and expand ideas creatively.",
]

DEFAULT_DOMAIN = "general"

_DEFAULT_FILTER_CFG = {
    "min_resp_words": cfg.filter.min_response_words, "max_resp_words": cfg.filter.max_response_words,
    "min_d2": cfg.filter.min_distinct2, "require_code": False, "require_numbers": False,
}

_DEFAULT_DOMAINS_FILE = str(project_dir() / "configs" / "domain_prompts.json")

MIN_INSTRUCTION_WORDS = cfg.filter.min_instruction_words
MAX_INSTRUCTION_WORDS = cfg.filter.max_instruction_words
MIN_RESPONSE_WORDS    = cfg.filter.min_response_words
MAX_RESPONSE_WORDS    = cfg.filter.max_response_words
MIN_DISTINCT2         = cfg.filter.min_distinct2


def load_domain_registry(domains_file: Path) -> tuple[dict, dict]:
    """Load domain system prompts and filter configs from a JSON registry.

    Returns (prompt_pools, filter_configs) where keys are domain names.
    Falls back gracefully if the file is missing or malformed.
    """
    if not domains_file.exists():
        LOG.warning("Domain registry not found: %s — using built-in general prompts.", domains_file)
        return {DEFAULT_DOMAIN: SYSTEM_PROMPTS}, {DEFAULT_DOMAIN: _DEFAULT_FILTER_CFG}

    try:
        with open(domains_file) as f:
            registry = json.load(f)

        prompt_pools: dict[str, list[str]] = {}
        filter_configs: dict[str, dict] = {}
        for key, val in registry.items():
            if key.startswith("_"):
                continue
            flt = val.get("filter", {})
            prompt_pools[key] = val.get("system_prompts", SYSTEM_PROMPTS)
            filter_configs[key] = {
                "min_resp_words":  flt.get("min_resp_words",  _DEFAULT_FILTER_CFG["min_resp_words"]),
                "max_resp_words":  flt.get("max_resp_words",  _DEFAULT_FILTER_CFG["max_resp_words"]),
                "min_d2":          flt.get("min_d2",          _DEFAULT_FILTER_CFG["min_d2"]),
                "require_code":    flt.get("require_code",    False),
                "require_numbers": flt.get("require_numbers", False),
            }
        LOG.info("Loaded %d domains from %s", len(prompt_pools), domains_file)
        return prompt_pools, filter_configs
    except (json.JSONDecodeError, KeyError, OSError) as e:
        LOG.error("Failed to load domain registry %s: %s — using built-in general prompts.", domains_file, e)
        return {DEFAULT_DOMAIN: SYSTEM_PROMPTS}, {DEFAULT_DOMAIN: _DEFAULT_FILTER_CFG}


def passes_filter(instruction: str, response: str, filter_cfg: dict) -> bool:
    """Return True if the (instruction, response) pair passes all quality checks."""
    import re
    if not instruction or not response:
        return False
    iw = len(instruction.split())
    rw = len(response.split())
    if not (MIN_INSTRUCTION_WORDS <= iw <= MAX_INSTRUCTION_WORDS):
        return False
    if not (filter_cfg["min_resp_words"] <= rw <= filter_cfg["max_resp_words"]):
        return False
    if is_refusal(response):
        return False
    if is_noise(response) or is_noise(instruction):
        return False
    if _distinct2(response) < filter_cfg["min_d2"]:
        return False
    if filter_cfg.get("require_code") and not re.search(r"```|`[^`]+`", response):
        return False
    if filter_cfg.get("require_numbers") and not re.search(r"\d", response):
        return False
    return True
