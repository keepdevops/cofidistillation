"""bf16 model loading, the synthetic-data folder, reference-models folder, llama-server name and local tokenizer are defined once."""
from __future__ import annotations

import ast
from types import SimpleNamespace

from distill.compute.backends import cpp_utils, loader_backends
from distill.compute.eval import compare
from distill.infra import artifacts, train_utils
from distill.infra.paths import project_dir

ROOT = project_dir()
SRCS = [ROOT / p / "src" / "distill" for p in ("data", "compute", "ui")]


def _files():
    return [p for s in SRCS for p in s.rglob("*.py")]


def _strings(p):
    return [n.value for n in ast.walk(ast.parse(p.read_text())) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def test_load_bf16_causal_lm_passes_the_cache_and_offline_flags(monkeypatch):
    import transformers
    seen = {}
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: seen.update(a=a, k=k) or "m")
    assert train_utils.load_bf16_causal_lm("id", "/c", True) == "m"
    assert seen["a"] == ("id",) and str(seen["k"]["torch_dtype"]) == "torch.bfloat16"
    assert (seen["k"]["device_map"], seen["k"]["cache_dir"], seen["k"]["local_files_only"]) == ("auto", "/c", True)
    offenders = [f"{p.name}:{n.lineno}" for p in _files() if p.name != "train_utils.py"
                 for n in ast.walk(ast.parse(p.read_text())) if isinstance(n, ast.Call)
                 and getattr(n.func, "attr", "") == "from_pretrained"
                 and any(k.arg == "torch_dtype" and getattr(k.value, "attr", "") == "bfloat16" for k in n.keywords)
                 and {"device_map", "cache_dir", "local_files_only"} <= {k.arg for k in n.keywords}]
    assert not offenders, offenders


def test_folder_and_binary_names_spelled_once():
    assert artifacts.SYNTH_DATA_DIR == "synthetic_data" and compare.REFERENCE_MODELS_DIR == "reference_models"
    assert cpp_utils.LLAMA_SERVER_BIN == "llama-server"
    # a step name like "synthetic_data" in agent.py is not the folder, so look at path joins and binary lookups only
    offenders = []
    for p in _files():
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div) and getattr(n.right, "value", None) in ("synthetic_data", "reference_models"):
                if not (p.name == "artifacts.py"):
                    offenders.append(f"{p.name}:{n.lineno}")
            if isinstance(n, ast.Call) and getattr(n.func, "id", "") in ("get_binary", "_find_binary") and getattr(n.args[0], "value", None) == "llama-server":
                offenders.append(f"{p.name}:{n.lineno}")
    assert not offenders, offenders
    compare_src = next(p for p in _files() if p.name == "compare.py")
    assert _strings(compare_src).count("reference_models") == 1


def test_local_tokenizer_helper(monkeypatch):
    import transformers
    seen = []
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: seen.append((a, k)) or "t")
    assert loader_backends._local_tokenizer("/m") == "t" and seen == [(("/m",), {"local_files_only": True})]
    src = (ROOT / "compute/src/distill/compute/backends/loader_backends.py").read_text()
    assert src.count("AutoTokenizer.from_pretrained(model_path, local_files_only=True)") == 1
