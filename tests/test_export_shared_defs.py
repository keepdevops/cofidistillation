"""Export results, export labels and quant methods are each defined once."""
from __future__ import annotations

import ast

from distill.compute.backends import llama_struct_bridge as lb, struct_wrappers as sw
from distill.compute.export import export_matrix as em
from distill.compute.export.result import export_result
from distill.compute.training.backends.alignment_common import alignment_result
from distill.infra.paths import project_dir
from distill.ui.tabs import swarm_utils as su

SRC = project_dir() / "compute" / "src" / "distill" / "compute"


def test_export_result_shape():
    assert export_result("awq", error="no cuda") == {"output_path": "", "format": "awq", "error": "no cuda"}
    assert export_result("onnx", "/o", files=["a"]) == {"output_path": "/o", "format": "onnx", "files": ["a"], "error": ""}


def test_alignment_result_omits_metrics_unless_given():
    assert alignment_result(error="x") == {"output_path": "", "error": "x"}
    assert alignment_result("/o", metrics={"loss": 1}) == {"output_path": "/o", "error": "", "metrics": {"loss": 1}}


def test_exporters_do_not_hand_build_result_dicts():
    offenders = []
    for name in ("awq_gptq_export.py", "exl2_export.py", "onnx_export.py"):
        for n in ast.walk(ast.parse((SRC / "export" / name).read_text())):
            if isinstance(n, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == "output_path" for k in n.keys):
                offenders.append(f"{name}:{n.lineno}")
    assert not offenders, "use export_result():\n  " + "\n  ".join(offenders)


def test_ui_export_labels_come_from_the_export_matrix():
    assert su.EXPORT_FORMATS == list(em.LABEL_TO_KEY)
    assert set(su._SWARM_BACKENDS) == set(em.LABEL_TO_KEY.values())
    assert set(su.DEFAULT_EXPORT_FORMATS) <= set(su.EXPORT_FORMATS)


def test_every_quant_preset_is_a_valid_method():
    assert set(lb.quant_preset_names()) <= sw.QUANT_METHODS
