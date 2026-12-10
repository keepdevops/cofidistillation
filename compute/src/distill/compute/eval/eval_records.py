"""Lenient, schema-validated readers for eval result files.

Every field is optional and unknown keys are ignored, so legacy result files
(written before provenance was recorded) and partially written ones load as
"not recorded" instead of crashing the UI. Failures are logged and returned
as a status string, never swallowed silently.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional, TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError
from distill.infra.artifacts import BENCHMARK_RESULTS_FILE, PERPLEXITY_RESULTS_FILE, QUALITY_METRICS_FILE

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class _Lenient(BaseModel):
    model_config = ConfigDict(extra="ignore")


class JudgeBlock(_Lenient):
    enabled: Optional[bool] = None
    teacher: Optional[str] = None
    avg_score: Optional[float] = None
    n_scored: Optional[int] = None
    scores: list[float] = []


class SampleRow(_Lenient):
    distinct_1: Optional[float] = None
    distinct_2: Optional[float] = None
    judge_score: Optional[float] = None


class QualityProvenance(_Lenient):
    backend: Optional[str] = None
    dataset: Optional[str] = None
    n_samples_requested: Optional[int] = None
    val_split_seed: Optional[int] = None
    max_new_tokens: Optional[int] = None
    temperature: Optional[float] = None
    generation_seeded: Optional[bool] = None
    prompt_format: Optional[str] = None
    judge_model: Optional[str] = None


class QualityFile(_Lenient):
    timestamp: Optional[str] = None
    checkpoint: Optional[str] = None
    n_samples_generated: Optional[int] = None
    n_samples_passed: Optional[int] = None
    judge: Optional[JudgeBlock] = None
    samples: list[SampleRow] = []
    provenance: Optional[QualityProvenance] = None


class PerplexityFile(_Lenient):
    step: Optional[int] = None
    eval_loss: Optional[float] = None
    eval_perplexity: Optional[float] = None
    n_samples: Optional[int] = None
    max_length: Optional[int] = None
    backend: Optional[str] = None
    dataset: Optional[str] = None
    timestamp: Optional[str] = None


class BenchFile(_Lenient):
    step: Optional[int] = None
    wikitext2_perplexity: Optional[float] = None
    n_sequences: Optional[int] = None
    max_length: Optional[int] = None
    backend: Optional[str] = None
    dataset: Optional[str] = None
    timestamp: Optional[str] = None
    regression_status: Optional[str] = None


class StageRecord(_Lenient):
    source: Optional[str] = None
    recorded_at: Optional[str] = None
    settings: dict[str, Any] = {}


class TrainingFile(_Lenient):
    stages: dict[str, StageRecord] = {}


def load_record(path: Path, cls: type[T]) -> tuple[Optional[T], str]:
    """Load and validate *path* as *cls*. Returns (record, status).

    status is "ok", "missing", or "unreadable: <reason>" (also logged).
    """
    if not path.exists():
        return None, "missing"
    try:
        return cls.model_validate(json.loads(path.read_text())), "ok"
    except (json.JSONDecodeError, ValidationError, OSError) as exc:
        logger.error("Could not read %s: %s", path, exc)
        return None, f"unreadable: {type(exc).__name__}"


class ModelRecord:
    """Everything the comparison needs to know about one model directory."""

    def __init__(self, path: Path):
        self.path = path
        self.exists = path.is_dir()
        self.quality, self.quality_status = load_record(path / QUALITY_METRICS_FILE, QualityFile)
        self.ppl, self.ppl_status = load_record(path / PERPLEXITY_RESULTS_FILE, PerplexityFile)
        self.bench, self.bench_status = load_record(path / BENCHMARK_RESULTS_FILE, BenchFile)
        self.training, self.training_status = load_record(path / "training_run.json", TrainingFile)
