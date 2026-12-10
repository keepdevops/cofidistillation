"""Pipeline step: run the verifier once on the winning model and return its verdict."""
from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

from distill.infra.artifacts import ADAPTER_CONFIG_FILE
from distill.compute.training.backends.run_manifest import write_run_manifest
from distill.compute.verify.result import REPORT_NAME

LOG = logging.getLogger(__name__)
UNCHECKED = "NOT_CHECKED"


def _method(output_dir: Path) -> str:
    return "lora" if (output_dir / ADAPTER_CONFIG_FILE).exists() else "logits"


def run_verify_step(args, output_dir: Path, project_root: Path, teacher: str) -> str:
    """Verdict PASS / FAIL / NOT_CHECKED. Never raises: the run is logged either way."""
    if not getattr(args, "verify_eval_data", None):
        LOG.info("verify: no --verify_eval_data given, skipping the definition-of-done check")
        return UNCHECKED
    train = getattr(args, "verify_train_data", None) or args.dataset
    hp = {"temperature": args.temperature, "epochs": args.epochs, "lora_r": args.lora_r,
          "max_samples": args.max_samples, "alpha": getattr(args, "alpha", None)}
    hp = {k: v for k, v in hp.items() if v is not None}
    write_run_manifest(output_dir, args, backend=getattr(args, "backend", "unknown"), hyperparameters=hp,
                       captured_at="verify-time", overwrite=False)
    cmd = [sys.executable, "-m", "distill.compute.verify", "--method", _method(output_dir),
           "--checkpoint", str(output_dir), "--teacher", teacher,
           "--train-data", str(train), "--eval-data", args.verify_eval_data, "--allow-unchecked"]
    LOG.info("verify: %s", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=project_root, capture_output=True, text=True)
    LOG.info("verify output:\n%s", proc.stdout)
    report = output_dir / REPORT_NAME
    if not report.exists():
        LOG.error("verify wrote no report (exit %s): %s", proc.returncode, proc.stderr[-2000:])
        return "FAIL"
    return json.loads(report.read_text())["verdict"]
