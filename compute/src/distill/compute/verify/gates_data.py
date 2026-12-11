"""Gates that read files only (no torch): isolation, eval size, SFT format and duplicates, manifest, license."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from distill.data.deduplication import shingle_signature
from distill.compute.training.backends.run_manifest import MANIFEST_NAME
from distill.infra.config import cfg

from distill.compute.verify.result import GateResult, failed, passed, unchecked
from distill.compute.verify.schema import (
    extract_prompt, extract_response, normalize_prompt, read_jsonl,
)

_MANIFEST_KEYS = ("seed", "hyperparameters", "git_commit")


def _prompts(rows: list[dict], label: str) -> tuple[list[str], int]:
    out, bad = [], 0
    for row in rows:
        p = extract_prompt(row)
        if p is None:
            bad += 1
        else:
            out.append(normalize_prompt(p))
    return out, bad


def _fuzzy_leaks(train: list[str], evals: list[str], cutoff: float) -> int:
    """Count train prompts whose shingle Jaccard with any eval prompt is >= cutoff."""
    sigs = [shingle_signature(e) for e in evals]
    index: dict[int, list[int]] = defaultdict(list)
    for i, sig in enumerate(sigs):
        for h in sig:
            index[h].append(i)
    leaks = 0
    for text in train:
        sig = shingle_signature(text)
        shared: dict[int, int] = defaultdict(int)
        for h in sig:
            for i in index.get(h, ()):
                shared[i] += 1
        if any(n / (len(sig) + len(sigs[i]) - n) >= cutoff for i, n in shared.items()):
            leaks += 1
    return leaks


def check_data_isolation(train_path: str, eval_path: str) -> GateResult:
    name = "data_isolation"
    train, bad_t = _prompts(read_jsonl(train_path), "train")
    evals, bad_e = _prompts(read_jsonl(eval_path), "eval")
    if not train or not evals:
        return failed(name, f"nothing to compare: {len(train)} train / {len(evals)} eval prompts extracted")
    if bad_t or bad_e:
        return failed(name, f"{bad_t} train and {bad_e} eval rows have no extractable prompt field")
    exact = len(set(train) & set(evals))
    fuzzy = _fuzzy_leaks(train, evals, cfg.verify.leak_jaccard)
    detail = f"compared {len(train)} train x {len(evals)} eval: {exact} exact, {fuzzy} fuzzy (>= {cfg.verify.leak_jaccard})"
    if exact or fuzzy:
        return failed(name, detail, value=fuzzy, threshold=0)
    return passed(name, detail, value=0, threshold=0)


def check_eval_size(n_rows: int) -> GateResult:
    need = cfg.verify.min_eval_rows
    if n_rows < need:
        return failed("eval_set_size", f"{n_rows} eval rows; need >= {need} for the retention ratio to mean anything",
                      value=n_rows, threshold=need)
    return passed("eval_set_size", f"{n_rows} rows", value=n_rows, threshold=need)


def check_sft_format(train_path: str) -> GateResult:
    name = "sft_format"
    rows = read_jsonl(train_path)
    if not rows:
        return failed(name, "empty training set")
    empty = sum(1 for r in rows if not (extract_response(r) or "").strip())
    with_reason = [r for r in rows if "finish_reason" in r]
    truncated = sum(1 for r in with_reason if r["finish_reason"] != "stop")
    if empty or truncated:
        return failed(name, f"{empty} empty responses, {truncated} truncated of {len(rows)}", value=empty + truncated, threshold=0)
    if len(with_reason) < len(rows):
        return unchecked(name, f"no empty responses, but finish_reason is recorded on only {len(with_reason)}/{len(rows)} rows")
    return passed(name, f"{len(rows)} rows, 0 empty, 0 truncated", value=0, threshold=0)


def check_sft_duplicates(train_path: str) -> GateResult:
    name = "sft_near_duplicates"
    texts, _ = _prompts(read_jsonl(train_path), "train")
    if not texts:
        return failed(name, "no prompts extracted")
    dups = _self_dups(texts, cfg.verify.dup_jaccard)
    pct = 100 * dups / len(texts)
    detail = f"{dups}/{len(texts)} ({pct:.2f}%) near-duplicate prompts at Jaccard >= {cfg.verify.dup_jaccard}"
    ok = pct <= cfg.verify.max_dup_pct
    return (passed if ok else failed)(name, detail, pct, cfg.verify.max_dup_pct)


def _self_dups(texts: list[str], cutoff: float) -> int:
    sigs = [shingle_signature(t) for t in texts]
    index: dict[int, list[int]] = defaultdict(list)
    dups = 0
    for i, sig in enumerate(sigs):
        shared: dict[int, int] = defaultdict(int)
        for h in sig:
            for j in index.get(h, ()):
                shared[j] += 1
            index[h].append(i)
        if any(n / (len(sig) + len(sigs[j]) - n) >= cutoff for j, n in shared.items()):
            dups += 1
    return dups


def load_manifest(checkpoint: str) -> dict | None:
    path = Path(checkpoint) / MANIFEST_NAME
    return json.loads(path.read_text()) if path.exists() else None


def check_manifest(checkpoint: str) -> GateResult:
    name = "run_manifest"
    manifest = load_manifest(checkpoint)
    if manifest is None:
        return failed(name, f"{MANIFEST_NAME} missing from {checkpoint}")
    missing = [k for k in _MANIFEST_KEYS if not manifest.get(k)]
    if missing:
        return failed(name, f"manifest lacks {missing}")
    return passed(name, f"seed={manifest['seed']} commit={str(manifest['git_commit'])[:10]}")


def check_license(checkpoint: str, attested: str = "") -> GateResult:
    """The teacher's license must be on the allowlist. It comes from the manifest, recorded at training time;
    ``attested`` (``--teacher-license`` on the verifier) fills in only when the manifest has none, and the two
    must agree when both exist."""
    name = "teacher_license"
    manifest = load_manifest(checkpoint) or {}
    recorded = str(manifest.get("teacher_license", "")).strip().lower()
    given = (attested or "").strip().lower()
    if recorded and given and recorded != given:
        return failed(name, f"manifest records '{recorded}' but --teacher-license says '{given}'")
    lic, source = (recorded, "recorded in the manifest") if recorded else (given, "attested at verify time, not in the manifest")
    if not lic:
        return unchecked(name, "no teacher_license recorded in the manifest (train with --teacher_license, or pass --teacher-license)")
    if lic not in cfg.verify.allowed_licenses:
        return failed(name, f"teacher license '{lic}' ({source}) is not in the allowlist {cfg.verify.allowed_licenses}")
    return passed(name, f"teacher license '{lic}' allowed ({source})")
