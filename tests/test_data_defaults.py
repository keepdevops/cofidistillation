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


def test_magpie_and_synth_cli_match_cfg_datagen(monkeypatch):
    from distill.data import magpie, synth
    monkeypatch.setattr(sys, "argv", ["magpie", "--output_dir", "x"])
    m = magpie.parse_args()
    assert (m.n, m.batch_size, m.inst_temp, m.resp_temp) == (
        cfg.datagen.magpie_n, cfg.datagen.magpie_batch_size,
        cfg.datagen.magpie_inst_temp, cfg.datagen.magpie_resp_temp)
    monkeypatch.setattr(sys, "argv", ["synth", "--output_dir", "x"])
    s = synth.parse_args()
    assert (s.n_generate, s.batch_size, s.temperature, s.seed_examples) == (
        cfg.datagen.synth_n_generate, cfg.datagen.synth_batch_size,
        cfg.datagen.synth_temperature, cfg.datagen.synth_seed_examples)


def test_both_filters_share_the_word_limits():
    from distill.data import filter_rules, magpie_filter
    f = cfg.filter
    for mod in (filter_rules, magpie_filter):
        assert (mod.MIN_INSTRUCTION_WORDS, mod.MAX_INSTRUCTION_WORDS, mod.MAX_RESPONSE_WORDS) == (
            f.min_instruction_words, f.max_instruction_words, f.max_response_words), mod.__name__
