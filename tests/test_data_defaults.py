"""The data tools, the agent and the UI must start from the same dataset and filter thresholds."""
from __future__ import annotations

import sys

import pytest

from distill.infra.config import cfg


def test_one_default_dataset():
    from distill.config.presets import DEFAULT_DATASET
    assert DEFAULT_DATASET == cfg.models.default_dataset


def test_filter_cli_matches_cfg(monkeypatch):
    from distill.data import filter as f
    monkeypatch.setattr(sys, "argv", ["filter", "--output_dir", "x"])
    a = f.parse_args()
    assert (a.min_response_words, a.min_distinct2, a.jaccard_threshold, a.dataset) == \
           (cfg.filter.min_response_words, cfg.filter.min_distinct2, cfg.filter.max_jaccard,
            cfg.models.default_dataset)


def test_synth_cli_matches_cfg(monkeypatch):
    from distill.data import synth
    monkeypatch.setattr(sys, "argv", ["synth", "--output_dir", "x"])
    a = synth.parse_args()
    assert (a.min_distinct2, a.jaccard_threshold) == (cfg.filter.min_distinct2, cfg.filter.max_jaccard)


def test_agent_and_filter_cli_agree(monkeypatch):
    """The agent passes its own --filter_* defaults down; they must equal the standalone filter's."""
    from distill.compute.orchestration.arg_parser import build_arg_parser
    from distill.data import filter as f
    monkeypatch.setattr(sys, "argv", ["filter", "--output_dir", "x"])
    standalone = f.parse_args()
    agent = build_arg_parser().parse_args([])
    assert (agent.filter_min_response_words, agent.filter_min_distinct2, agent.filter_jaccard) == \
           (standalone.min_response_words, standalone.min_distinct2, standalone.jaccard_threshold)


def test_magpie_filter_defaults_match_cfg():
    from distill.data import magpie_filter as m
    assert (m.MIN_RESPONSE_WORDS, m.MIN_DISTINCT2) == (cfg.filter.min_response_words, cfg.filter.min_distinct2)
