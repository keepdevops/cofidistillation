"""--teacher_license: recorded by the trainers, checked by the verifier."""
from __future__ import annotations

import argparse
import json

import pytest

from distill.compute.training.backends.cli_args import add_model_args
from distill.compute.training.backends.run_manifest import MANIFEST_NAME, write_run_manifest
from distill.compute.verify import gates_data as gd
from distill.compute.verify.result import FAIL, NOT_CHECKED, PASS


def manifest_dir(tmp_path, license_text):
    (tmp_path / MANIFEST_NAME).write_text(json.dumps({"teacher_license": license_text, "seed": 1}))
    return str(tmp_path)


def test_both_flag_spellings_parse_into_the_same_field():
    p = argparse.ArgumentParser()
    add_model_args(p)
    assert p.parse_args(["--teacher_license", "apache-2.0"]).teacher_license == "apache-2.0"
    assert p.parse_args(["--teacher-license", "mit"]).teacher_license == "mit"
    assert p.parse_args([]).teacher_license == ""


def test_the_manifest_records_the_flag_and_trims_it(tmp_path):
    ns = argparse.Namespace(teacher_license="  apache-2.0 ", seed=3, teacher="t", student="s", dataset="d")
    path = write_run_manifest(tmp_path, ns, "mlx")
    assert json.loads(path.read_text())["teacher_license"] == "apache-2.0"


def test_a_run_without_the_flag_records_nothing(tmp_path):
    path = write_run_manifest(tmp_path, argparse.Namespace(seed=3), "mlx")
    assert json.loads(path.read_text())["teacher_license"] == ""


def test_recorded_allowed_license_passes(tmp_path):
    assert gd.check_license(manifest_dir(tmp_path, "Apache-2.0")).status == PASS


def test_nothing_recorded_or_given_is_not_checked(tmp_path):
    assert gd.check_license(manifest_dir(tmp_path, "")).status == NOT_CHECKED


def test_verify_time_attestation_fills_a_blank_manifest_and_says_so(tmp_path):
    r = gd.check_license(manifest_dir(tmp_path, ""), "apache-2.0")
    assert r.status == PASS and "not in the manifest" in r.detail


def test_attestation_contradicting_the_manifest_fails(tmp_path):
    r = gd.check_license(manifest_dir(tmp_path, "apache-2.0"), "mit")
    assert r.status == FAIL and "apache-2.0" in r.detail and "mit" in r.detail


@pytest.mark.parametrize("lic", ["qwen", "proprietary"])
def test_a_license_off_the_allowlist_fails(tmp_path, lic):
    assert gd.check_license(manifest_dir(tmp_path, lic)).status == FAIL
