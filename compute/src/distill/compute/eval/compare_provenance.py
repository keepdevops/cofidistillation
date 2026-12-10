"""Provenance rows, mismatch/missing/uncertainty notes, and the top-level builder.

Companion to compare.py (kept separate for the 300-LOC modular constraint).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from .compare import NOT_REC, label_for, metric_rows, parse_refs
from .eval_records import ModelRecord
from distill.infra.artifacts import BENCHMARK_RESULTS_FILE, PERPLEXITY_RESULTS_FILE, QUALITY_METRICS_FILE

logger = logging.getLogger(__name__)

COMPARABLE = (
    "Quality backend", "Quality samples generated", "Judge model", "Sampling",
    "Perplexity backend", "Perplexity val samples",
    "Benchmark backend", "Benchmark sequences x length",
)


def training_summary(rec: ModelRecord) -> str:
    if rec.training is None or not rec.training.stages:
        return "no training_run.json (settings unknown)"
    out = []
    for stage, st in rec.training.stages.items():
        s = st.settings
        bits = []
        if s.get("learning_rate") is not None:
            bits.append(f"lr {s['learning_rate']:g}")
        if s.get("total_steps") is not None:
            bits.append(f"{s['total_steps']} steps")
        if s.get("beta") is not None:
            bits.append(f"beta {s['beta']:g}")
        if s.get("num_generations") is not None:
            bits.append(f"{s['num_generations']} gens")
        if s.get("max_new_tokens") is not None:
            bits.append(f"max_new {s['max_new_tokens']}")
        if s.get("lora_r") is not None:
            bits.append(f"LoRA r{s['lora_r']}")
        out.append(f"{stage}: {', '.join(bits) or 'no settings'} [{st.source or 'unknown source'}]")
    return "; ".join(out)


def _opt(value) -> str:
    return NOT_REC if value is None else str(value)


def _ts(value) -> str:
    """'2026-12-09T17:51:20.37+00:00' -> '2026-12-09 17:51 UTC'."""
    return NOT_REC if not value else str(value)[:16].replace("T", " ") + " UTC"


def provenance_rows(recs: list[ModelRecord]) -> list[list[str]]:
    def qp(r, attr):
        return getattr(r.quality.provenance, attr, None) if r.quality and r.quality.provenance else None

    def sampling(r):
        t, seeded = qp(r, "temperature"), qp(r, "generation_seeded")
        if t is None:
            return NOT_REC
        return f"temp {t:g}, " + ("seeded" if seeded else "unseeded (varies run to run)")

    def judge_model(r):
        j = r.quality.judge if r.quality else None
        if j is None or j.enabled is False:
            return "judge off" if r.quality else "—"
        return _opt(qp(r, "judge_model") or j.teacher)

    def step(r):
        steps = [x.step for x in (r.ppl, r.bench) if x and x.step is not None]
        return f"step {steps[-1]}" if steps else NOT_REC

    rows = [
        ("Directory", lambda r: str(r.path) + ("" if r.exists else "  (NOT FOUND)")),
        ("Checkpoint / step", step),
        ("Quality eval at", lambda r: _ts(r.quality.timestamp) if r.quality else "—"),
        ("Quality backend", lambda r: _opt(qp(r, "backend")) if r.quality else "—"),
        ("Quality samples generated", lambda r: _opt(r.quality.n_samples_generated) if r.quality else "—"),
        ("Sampling", lambda r: sampling(r) if r.quality else "—"),
        ("Judge model", judge_model),
        ("Perplexity eval at", lambda r: _ts(r.ppl.timestamp) if r.ppl else "—"),
        ("Perplexity backend", lambda r: _opt(r.ppl.backend) if r.ppl else "—"),
        ("Perplexity val samples", lambda r: _opt(r.ppl.n_samples) if r.ppl else "—"),
        ("Benchmark eval at", lambda r: _ts(r.bench.timestamp) if r.bench else "—"),
        ("Benchmark backend", lambda r: _opt(r.bench.backend) if r.bench else "—"),
        ("Benchmark sequences x length",
         lambda r: f"{_opt(r.bench.n_sequences)} x {_opt(r.bench.max_length)}" if r.bench else "—"),
        ("Training", training_summary),
    ]
    return [[name] + [fn(r) for r in recs] for name, fn in rows]


def _mismatch_notes(labels: list[str], prov: list[list[str]]) -> list[str]:
    notes = []
    for row in prov:
        if row[0] not in COMPARABLE:
            continue
        vals = dict(zip(labels, row[1:]))
        known = {v for v in vals.values() if v not in (NOT_REC, "—")}
        unknown = [k for k, v in vals.items() if v == NOT_REC]
        if len(known) > 1:
            notes.append(f"⚠️ **{row[0]}** differs: " + "; ".join(f"{k}: {v}" for k, v in vals.items()))
        elif known and unknown:
            notes.append(f"ℹ️ **{row[0]}** not recorded for {', '.join(unknown)} (older run); "
                         "comparability unknown")
    return notes


def _missing_notes(labels: list[str], recs: list[ModelRecord]) -> list[str]:
    notes = []
    for label, r in zip(labels, recs):
        if not r.exists:
            notes.append(f"❌ **{label}**: directory not found")
            continue
        for fname, status in ((QUALITY_METRICS_FILE, r.quality_status),
                              (PERPLEXITY_RESULTS_FILE, r.ppl_status),
                              (BENCHMARK_RESULTS_FILE, r.bench_status)):
            if status == "missing":
                notes.append(f"ℹ️ **{label}**: no `{fname}` — run that eval to fill it in")
            elif status != "ok":
                notes.append(f"❌ **{label}**: `{fname}` {status} (see server log)")
    return notes


UNCERTAINTY_NOTE = (
    "**How to read the uncertainty.** ± is a 95% interval (t-distribution) from the per-sample values "
    "saved with each quality run. distinct-n is the mean over the *passed* samples (the saved headline averages "
    "all generated responses, so can differ slightly). The judge average excludes replies with no parseable "
    "number; counts are shown. The last column tests this model against the first reference (Welch t-test; "
    "prompts overlap between models, so samples are treated as independent, which is conservative). "
    "Perplexity is deterministic for a given model and data, so no interval is shown; Alpaca perplexity uses "
    "only the number of validation samples listed."
)


@dataclass
class Comparison:
    metric_headers: list
    metric_rows: list
    prov_headers: list
    prov_rows: list
    notes: str


def build_comparison(model_dir: str, refs_text: str) -> Comparison:
    model_dir = (model_dir or "").strip()
    if not model_dir:
        return Comparison([], [], [], [], "Enter a model directory above.")
    paths = [Path(model_dir).expanduser()] + parse_refs(refs_text)
    taken: set[str] = set()
    labels = [label_for(p, taken) for p in paths]
    recs = [ModelRecord(p) for p in paths]

    prov = provenance_rows(recs)
    notes = _missing_notes(labels, recs) + _mismatch_notes(labels, prov)
    if len(recs) == 1:
        notes.insert(0, "ℹ️ No reference models pinned — add directories above to compare "
                        "against a base model or teacher.")
    notes.append(UNCERTAINTY_NOTE)

    head = ["Metric", f"{labels[0]} (this model)"] + labels[1:]
    ref_col = f"This model vs {labels[1]}" if len(labels) > 1 else "vs reference"
    return Comparison(head + [ref_col], metric_rows(recs), ["Setting"] + head[1:], prov,
                      "\n\n".join(notes))
