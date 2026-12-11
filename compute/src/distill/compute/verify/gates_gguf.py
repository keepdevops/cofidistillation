"""gguf_export and gguf_parity gates: the student converts to GGUF, loads in llama-server and still answers.

The GGUF is built in a temporary folder (never in the shared llama models dir) and removed afterwards, so
verifying a run leaves nothing behind. The Q4 file is the one served, because that is the one deployed.
``gguf_parity`` then asks whether it answers the eval rows about as well as the HF student, using the same
paired interval as the other gates. No torch is imported here.
"""
from __future__ import annotations

import json
import logging
import socket
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

from pydantic import BaseModel, ValidationError

from distill.infra.config import cfg

from distill.compute.verify.gates_paired import paired_bootstrap, verdict
from distill.compute.verify.result import GateResult, failed, passed, unchecked
from distill.compute.verify.schema import EvalRow
from distill.compute.verify.scoring import norm, score

LOG = logging.getLogger(__name__)
EXPORT, PARITY = "gguf_export", "gguf_parity"
RESERVED_PORTS = frozenset({8010, 8002, 5006})        # other services on this machine
CONVERT_SCRIPT = "convert_hf_to_gguf.py"
GGUF_SUFFIX = ".gguf"


class _Message(BaseModel):
    content: str = ""


class _Choice(BaseModel):
    message: _Message


class ChatReply(BaseModel):
    """The only part of llama-server's /v1/chat/completions reply this gate relies on."""
    choices: list[_Choice]


def free_port() -> int:
    """An unused local port that is not one of the machine's own service ports."""
    for _ in range(20):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        if port not in RESERVED_PORTS:
            return port
    raise RuntimeError("could not find a free local port")


def llama_dir() -> Path | None:
    root = cfg.paths.llama_cpp_root
    if root is None:
        return None
    for d in (root, root / "llama.cpp"):
        if (d / CONVERT_SCRIPT).exists():
            return d
    return None


def _run(cmd: list[str], what: str) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-6:])
        raise RuntimeError(f"{what} failed (rc={proc.returncode}): {tail}")


def build_gguf(hf_dir: str, work: Path) -> tuple[Path, str]:
    """Convert to f16 GGUF, then quantize it; returns the file to serve and what it is."""
    from distill.compute.backends.cpp_utils import get_binary

    root = llama_dir()
    full = work / ("model-f16" + GGUF_SUFFIX)
    _run([sys.executable, str(root / CONVERT_SCRIPT), hf_dir, "--outfile", str(full), "--outtype", "f16"], "convert_hf_to_gguf")
    try:
        quant = get_binary("llama-quantize")
    except FileNotFoundError as exc:
        LOG.warning("%s; serving the f16 GGUF instead", exc)
        return full, "f16"
    out = work / (f"model-{cfg.verify.gguf_quant}" + GGUF_SUFFIX)
    _run([quant, str(full), str(out), cfg.verify.gguf_quant], "llama-quantize")
    return out, cfg.verify.gguf_quant


def ask(port: int, prompt: str) -> str:
    """One greedy chat turn against the local server; raises on any HTTP or schema problem."""
    return chat(port, [{"role": "user", "content": prompt}], cfg.verify.max_new_tokens)


def chat(port: int, messages: list[dict], max_tokens: int) -> str:
    """Greedy chat completion from the local llama-server, with the reply schema-checked."""
    body = json.dumps({"messages": messages, "temperature": 0, "max_tokens": max_tokens, "cache_prompt": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return ChatReply.model_validate_json(resp.read()).choices[0].message.content


def serve_and_answer(gguf: Path, rows: list[EvalRow]) -> tuple[list[bool], list[str]]:
    """Start llama-server on a spare port and answer every row; returns per-row hits and normalized answers."""
    from distill.compute.backends.cpp_utils import LlamaServer

    port = free_port()
    hits, answers = [], []
    with LlamaServer(str(gguf), port=port, n_parallel=1) as _srv:
        for row in rows:
            text = ask(port, row.prompt)
            answers.append(norm(text))
            hits.append(bool(score(text, row)))
    return hits, answers


def run(hf_dir: str, rows: list[EvalRow], student_hits: list[bool] | None, is_lora: bool) -> list[GateResult]:
    """Both gates; the second needs the HF student's per-row hits to compare against."""
    if is_lora:
        return [unchecked(EXPORT, "LoRA adapter: merge it into the base first (the GGUF converter needs full weights)"),
                unchecked(PARITY, "no GGUF to compare")]
    if llama_dir() is None:
        return [unchecked(EXPORT, f"llama.cpp with {CONVERT_SCRIPT} not found (set LLAMA_CPP_ROOT)"),
                unchecked(PARITY, "no GGUF to compare")]
    with tempfile.TemporaryDirectory(prefix="verify-gguf-") as tmp:
        try:
            gguf, kind = build_gguf(hf_dir, Path(tmp))
            hits, answers = serve_and_answer(gguf, rows)
        except (RuntimeError, OSError, TimeoutError, ValidationError, ValueError) as exc:
            LOG.error("GGUF export check failed: %s", exc, exc_info=True)
            return [failed(EXPORT, f"{type(exc).__name__}: {str(exc)[:300]}"), unchecked(PARITY, "no GGUF to compare")]
        size_gb = gguf.stat().st_size / 1e9
    empty = sum(1 for a in answers if not a)
    detail = f"{kind} GGUF {size_gb:.2f} GB converted, loaded in llama-server and answered {len(answers)} rows ({empty} empty)"
    export = failed(EXPORT, detail + "; empty answers mean the exported model emits nothing", empty, 0) if empty else passed(EXPORT, detail)
    return [export, parity(hits, student_hits, kind)]


def parity(gguf_hits: list[bool], student_hits: list[bool] | None, kind: str) -> GateResult:
    """GGUF accuracy minus HF student accuracy, as a paired interval against ``-max_gguf_drop`` points."""
    if not student_hits:
        return unchecked(PARITY, "no per-row results for the HF student to compare against")
    limit = -cfg.verify.max_gguf_drop
    n = len(gguf_hits)
    diff = 100 * (sum(gguf_hits) - sum(student_hits)) / n
    lo, hi, used = paired_bootstrap(gguf_hits, student_hits, lambda g, s: 100 * (g - s))
    detail = (f"{kind} GGUF {sum(gguf_hits) / n:.1%} vs HF student {sum(student_hits) / n:.1%} = {diff:+.1f} points, "
              f"{cfg.verify.ci_level:.0%} paired interval [{lo:+.1f}, {hi:+.1f}] over {n} rows ({used} resamples)")
    return verdict(PARITY, lo, hi, limit, detail, diff)
