#!/usr/bin/env python3
"""Smoke test for data_pipeline schema detection and prompt extraction.

Tests _detect_schema + _extract_pair with synthetic examples matching the
field structure of each supported dataset — no network required.

"""

from __future__ import annotations

import pytest

from distill.data.pipeline import (
    _detect_schema,
    _extract_pair,
    format_prompt_full,
    format_prompt_only,
)

CASES = [
    (
        "alpaca                  tatsu-lab/alpaca",
        {
            "instruction": "Explain gravity.",
            "input": "For a 10-year-old.",
            "output": "Gravity pulls things toward each other.",
        },
        "alpaca", "Explain gravity", "Gravity pulls",
    ),
    (
        "alpaca (no input)       bigcode/self-oss-instruct-sc2-exec-filter-50k",
        {
            "instruction": "Write a Python function to reverse a string.",
            "response": "def reverse(s):\n    return s[::-1]",
        },
        "alpaca", "Write a Python", "def reverse",
    ),
    (
        "sharegpt                teknium/OpenHermes-2.5",
        {
            "conversations": [
                {"from": "system", "value": "You are a helpful assistant."},
                {"from": "human",  "value": "What is the capital of France?"},
                {"from": "gpt",    "value": "The capital of France is Paris."},
            ]
        },
        "sharegpt", "What is the capital", "Paris",
    ),
    (
        "messages/ChatML         HuggingFaceH4/no_robots",
        {
            "prompt": "Write a haiku about rain.",
            "messages": [
                {"role": "user",      "content": "Write a haiku about rain."},
                {"role": "assistant", "content": "Rain taps on the glass,\nWhispering to those inside."},
            ],
            "category": "Creative Writing",
        },
        "messages", "Write a haiku", "Rain taps",
    ),
    (
        "dpo                     argilla/distilabel-capybara-dpo-7k-binarized",
        {
            "instruction": "Summarise the French Revolution in one sentence.",
            "chosen": [
                {"role": "user",      "content": "Summarise the French Revolution in one sentence."},
                {"role": "assistant", "content": "The French Revolution overthrew the monarchy."},
            ],
            "rejected": [
                {"role": "user",      "content": "Summarise the French Revolution in one sentence."},
                {"role": "assistant", "content": "France had a revolution."},
            ],
        },
        "dpo", "French Revolution", "overthrew",
    ),
    (
        "guanaco                 mlabonne/guanaco-llama2-1k",
        {
            "text": "### Human: What is 2+2?\n### Assistant: 2+2 equals 4.",
        },
        "guanaco", "What is 2+2", "equals 4",
    ),
]


@pytest.mark.parametrize("label,example,exp_schema,prompt_snip,resp_snip", CASES, ids=[c[0].split()[0] for c in CASES])
def test_schema_detection_and_prompt_extraction(label, example, exp_schema, prompt_snip, resp_snip):
    assert _detect_schema(example) == exp_schema

    prompt, response = _extract_pair(example)
    assert prompt_snip in prompt
    assert resp_snip in response

    full = format_prompt_full(example)
    only = format_prompt_only(example)
    assert "### Response:" in full
    assert "### Response:" in only
    if response:
        assert response in full
        assert response not in only
