"""Model comparison: metrics next to baselines, provenance, and uncertainty.

Pure logic (no gradio) so it can be checked from a plain Python call.

Design notes:
  * Intervals come from per-sample values already stored in quality_metrics.json
    (judge scores, distinct-1/2). Perplexity stores no per-sample losses and is
    deterministic for a given model + data, so no interval is invented for it.
  * distinct-n is the mean over the *passed* samples (the only ones stored),
    so the +/- is centered on the number beside it. The saved headline averages
    all generated responses and can differ slightly when some were rejected.
  * Settings that differ between columns are flagged: comparing unlike runs
    (different backend, sample count, judge model) must not look like-for-like.
"""
from __future__ import annotations

import logging
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from scipy import stats

from .eval_records import ModelRecord

logger = logging.getLogger(__name__)

NOT_REC = "not recorded"
MAX_REFS = 6
PPL_TOLERANCE = 0.10  # perplexity within +/-10% of the reference reads as "about the same"
ALPHA = 0.05


@dataclass
class Stat:
    mean: float
    ci: Optional[float]  # 95% half-width (t-distribution); None when n < 2
    n: int
    values: list


def mean_ci(values: list[float]) -> Optional[Stat]:
    n = len(values)
    if n == 0:
        return None
    m = statistics.fmean(values)
    if n < 2:
        return Stat(m, None, n, values)
    se = statistics.stdev(values) / math.sqrt(n)
    return Stat(m, float(stats.t.ppf(0.975, n - 1)) * se, n, values)


def _fmt(stat: Optional[Stat], digits: int = 2) -> str:
    if stat is None:
        return "—"
    ci = f" ± {stat.ci:.{digits}f}" if stat.ci is not None else ""
    return f"{stat.mean:.{digits}f}{ci}"


def _read_stat(stat_a: Optional[Stat], stat_b: Optional[Stat], higher_better: bool) -> str:
    """Welch test of this model (a) against the primary reference (b)."""
    if stat_a is None or stat_b is None or stat_a.n < 2 or stat_b.n < 2:
        return "—"
    diff = stat_a.mean - stat_b.mean
    p = float(stats.ttest_ind(stat_a.values, stat_b.values, equal_var=False).pvalue)
    if math.isnan(p):
        return "—"
    ptxt = "p<0.001" if p < 0.001 else f"p={p:.2f}"
    if p >= ALPHA:
        return f"≈ within noise (Δ{diff:+.2f}, {ptxt})"
    verdict = "✅ better" if (diff > 0) == higher_better else "⚠️ worse"
    return f"{verdict} (Δ{diff:+.2f}, {ptxt})"


def _read_ppl(this: Optional[float], ref: Optional[float]) -> str:
    if this is None or ref is None or ref <= 0 or this <= 0:
        return "—"
    r = this / ref
    if r > 1 + PPL_TOLERANCE:
        return f"⚠️ {r:.2f}x worse"
    if r < 1 - PPL_TOLERANCE:
        return f"✅ {1 / r:.2f}x better"
    return "≈ same (within 10%)"


def label_for(path: Path, taken: set[str]) -> str:
    name = path.name or str(path)
    if name in taken:
        name = f"{path.parent.name}/{path.name}"
    taken.add(name)
    return name


def parse_refs(text: str) -> list[Path]:
    out: list[Path] = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = Path(line).expanduser()
        if p not in out:
            out.append(p)
    return out[:MAX_REFS]


PINNED_FILE = ".pinned_refs"


def load_pinned_refs(project_root: Path) -> str:
    """Pinned reference dirs (one per line): the saved list, else reference_models/*.

    Stored server-side in reference_models/.pinned_refs (gitignored with the
    folder), so it survives restarts and works in any browser.
    """
    pinned = project_root / "reference_models" / PINNED_FILE
    if pinned.exists():
        try:
            return pinned.read_text()
        except OSError as exc:
            logger.error("Could not read %s: %s", pinned, exc)
    return default_reference_dirs(project_root)


def save_pinned_refs(project_root: Path, text: str) -> None:
    pinned = project_root / "reference_models" / PINNED_FILE
    try:
        pinned.parent.mkdir(parents=True, exist_ok=True)
        pinned.write_text((text or "").strip() + "\n")
    except OSError as exc:
        logger.error("Could not save pinned references to %s: %s", pinned, exc)
        raise


def default_reference_dirs(project_root: Path) -> str:
    """Reference dirs found under <project>/reference_models/ (one per line)."""
    root = project_root / "reference_models"
    if not root.is_dir():
        return ""
    return "\n".join(str(p) for p in sorted(root.iterdir()) if p.is_dir())


# ── Per-record extraction ─────────────────────────────────────────────────────

def _q_values(rec: ModelRecord, key: str) -> list[float]:
    if rec.quality is None:
        return []
    return [getattr(s, key) for s in rec.quality.samples if getattr(s, key) is not None]


def _judge_stat(rec: ModelRecord) -> Optional[Stat]:
    j = rec.quality.judge if rec.quality else None
    return mean_ci(j.scores) if j and j.enabled is not False and j.scores else None


def _judge_cell(rec: ModelRecord) -> str:
    stat = _judge_stat(rec)
    if stat is None:
        return "—"
    total = len(rec.quality.samples) or stat.n
    unparsed = total - stat.n
    note = f"{stat.n} of {total} scored" + (f", {unparsed} unparseable excluded" if unparsed > 0 else "")
    return f"{_fmt(stat)} ({note})"


def _ppl_cell(value: Optional[float], n: Optional[int], status: str, fname: str) -> str:
    if value is None:
        return "—" if status != "missing" else f"— (no {fname})"
    return f"{value:.2f}" + (f" (n={n})" if n else "")


def metric_rows(recs: list[ModelRecord]) -> list[list[str]]:
    this, ref = recs[0], (recs[1] if len(recs) > 1 else None)

    def row(name, cell, reading):
        return [name] + [cell(r) for r in recs] + [reading if ref else "no reference"]

    def ppl(r):
        return r.ppl.eval_perplexity if r.ppl else None

    def wiki(r):
        return r.bench.wikitext2_perplexity if r.bench else None

    def dist(key):
        return lambda r: mean_ci(_q_values(r, key))

    rows = [
        row("Alpaca perplexity ↓", lambda r: _ppl_cell(ppl(r), r.ppl.n_samples if r.ppl else None,
                                                           r.ppl_status, "perplexity_results.json"),
            _read_ppl(ppl(this), ppl(ref) if ref else None)),
        row("WikiText-2 perplexity ↓", lambda r: _ppl_cell(wiki(r), r.bench.n_sequences if r.bench else None,
                                                               r.bench_status, "benchmark_results.json"),
            _read_ppl(wiki(this), wiki(ref) if ref else None)),
    ]
    for label, key in (("distinct-1 ↑", "distinct_1"), ("distinct-2 ↑", "distinct_2")):
        rows.append(row(label, lambda r, k=key: _fmt(dist(k)(r), 3),
                        _read_stat(dist(key)(this), dist(key)(ref) if ref else None, True)))
    rows.append(row("Judge score (of 10) ↑", _judge_cell,
                    _read_stat(_judge_stat(this), _judge_stat(ref) if ref else None, True)))
    rows.append(row("Passed quality gates", lambda r: (
        f"{r.quality.n_samples_passed}/{r.quality.n_samples_generated}"
        if r.quality and r.quality.n_samples_generated is not None else "—"), ""))
    return rows
