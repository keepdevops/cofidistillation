"""distilled_vs_sft gate: did the teacher signal add anything over plain SFT on the same data?

``gain_over_base`` only shows the student learned the task; a plain fine-tune on the same labels would also
pass it. This gate measures a control (the same recipe with the KD term off, ``ce_alpha`` 1.0) and tests
distilled minus control accuracy with the paired bootstrap, so a PASS means the teacher helped. It is only a
fair test when the two runs differ in the loss alone, so the run manifests are compared first.
Pure Python: no torch needed.
"""
from __future__ import annotations

from distill.infra.config import cfg

from distill.compute.verify.gates_paired import mcnemar_exact, paired_bootstrap, verdict
from distill.compute.verify.result import GateResult, unchecked

NAME = "distilled_vs_sft"
MATCHED = ("dataset", "student", "seed")                                   # top-level manifest fields
MATCHED_HYPER = ("epochs", "batch_size", "max_samples", "lora_r")          # under "hyperparameters"
CONTROL_ALPHA = 0.999                                                      # the control must be all hard labels


def _hyper(manifest: dict, key: str):
    return (manifest.get("hyperparameters") or {}).get(key)


def mismatches(student: dict, control: dict) -> list[str]:
    """Everything that differs between the two runs other than the loss (and, noted but allowed, the learning rate)."""
    out = [f"{k} ({student.get(k)!r} vs {control.get(k)!r})" for k in MATCHED if student.get(k) != control.get(k)]
    out += [f"{k} ({_hyper(student, k)!r} vs {_hyper(control, k)!r})" for k in MATCHED_HYPER
            if _hyper(student, k) != _hyper(control, k)]
    return out


def distilled_vs_sft(student_hits: list[bool], control_hits: list[bool] | None,
                     student_manifest: dict | None, control_manifest: dict | None) -> GateResult:
    need, level = cfg.verify.min_gain_over_control, cfg.verify.ci_level
    if not student_hits:
        return unchecked(NAME, "no per-row results were recorded for the student")
    if control_hits is None:
        return unchecked(NAME, "no --control: pass a plain-SFT checkpoint (ce_alpha 1.0) trained on the same data to test that the teacher helped")
    if not student_manifest or not control_manifest:
        return unchecked(NAME, "both runs need a run_manifest.json to prove they differ only in the loss (pass --control-run-dir)")
    a_s, a_c = _hyper(student_manifest, "alpha"), _hyper(control_manifest, "alpha")
    if a_c is None or a_s is None:
        return unchecked(NAME, "a manifest does not record alpha, so the loss of the two runs cannot be confirmed")
    if a_c < CONTROL_ALPHA or a_s >= a_c:
        return unchecked(NAME, f"not a control: student alpha={a_s}, control alpha={a_c} (the control must be pure cross-entropy, alpha 1.0)")
    diff = mismatches(student_manifest, control_manifest)
    if diff:
        return unchecked(NAME, "not a matched control, the runs differ in: " + "; ".join(diff))
    lr_s, lr_c = _hyper(student_manifest, "learning_rate"), _hyper(control_manifest, "learning_rate")
    note = "" if lr_s == lr_c else f"; learning rates differ ({lr_s} vs {lr_c}), so each method was tuned separately"
    n = len(student_hits)
    diff_pts = 100 * (sum(student_hits) - sum(control_hits)) / n
    lo, hi, used = paired_bootstrap(student_hits, control_hits, lambda s, c: 100 * (s - c))
    only_d, only_c, p = mcnemar_exact(student_hits, control_hits)
    detail = (f"distilled {sum(student_hits) / n:.1%} vs plain-SFT {sum(control_hits) / n:.1%} = {diff_pts:+.1f} points, "
              f"{level:.0%} paired interval [{lo:+.1f}, {hi:+.1f}] over {n} rows ({used} resamples); "
              f"McNemar: distilled alone right on {only_d}, control alone on {only_c}, p={p:.3g}{note}")
    return verdict(NAME, lo, hi, need, detail, diff_pts)
