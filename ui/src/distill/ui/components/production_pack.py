"""Production Pack — one-click deployment bundle generator.

Produces a ZIP containing everything needed to deploy the distilled model:
  - Model weights (chosen export formats)
  - vLLM launch script + server config
  - llama.cpp server config
  - Docker Compose manifest
  - Inference example (Python + curl)
  - Export manifest (JSON summary)

Usage in the UI:
    from distill.ui.components.production_pack import ProductionPack
    pack = ProductionPack()
    pack.render()
"""
from __future__ import annotations

import json
import logging
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import gradio as gr

from .production_pack_templates import (
    _curl_example,
    _docker_compose,
    _inference_example,
    _llamacpp_script,
    _readme,
    _vllm_config,
    _vllm_script,
)

logger = logging.getLogger(__name__)


# ── Pack builder ───────────────────────────────────────────────────────────────

def build_pack(
    model_path: str,
    export_results: dict[str, Any],
    output_dir: str,
    system_prompt: str = "You are a helpful assistant.",
    vllm_port: int = 8000,
    llama_port: int = 8080,
) -> str:
    """Build a production deployment ZIP and return its path.

    Args:
        model_path:     Path to the trained model checkpoint.
        export_results: Dict of format_key → result dict from export_matrix.
        output_dir:     Where to write the ZIP.
        system_prompt:  Default system prompt for the served model.
        vllm_port:      Port for the vLLM server config.
        llama_port:     Port for the llama.cpp server config.

    Returns:
        Path to the produced ZIP file.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_name = Path(model_path).name or "distilled_model"

    files: dict[str, str] = {}

    # ── vLLM launch script ─────────────────────────────────────────────────
    gguf_path = _find_artifact(export_results, "safetensors", model_path)
    files["deploy/launch_vllm.sh"] = _vllm_script(gguf_path, vllm_port, system_prompt)
    files["deploy/vllm_config.json"] = json.dumps(_vllm_config(gguf_path, vllm_port), indent=2)

    # ── llama.cpp server script ────────────────────────────────────────────
    gguf_artifact = _find_artifact(export_results, "gguf", model_path)
    files["deploy/launch_llamacpp.sh"] = _llamacpp_script(gguf_artifact, llama_port, system_prompt)

    # ── Docker Compose ────────────────────────────────────────────────────
    files["deploy/docker-compose.yml"] = _docker_compose(
        model_name, gguf_path, vllm_port, llama_port
    )

    # ── Inference example ──────────────────────────────────────────────────
    files["examples/inference_example.py"] = _inference_example(vllm_port, system_prompt)
    files["examples/curl_example.sh"]      = _curl_example(vllm_port, system_prompt)

    # ── Export manifest ────────────────────────────────────────────────────
    manifest = _build_manifest_json(model_path, export_results, system_prompt)
    files["manifest.json"] = json.dumps(manifest, indent=2)

    # ── README ────────────────────────────────────────────────────────────
    files["README.md"] = _readme(model_name, manifest, vllm_port, llama_port)

    # ── ZIP it ────────────────────────────────────────────────────────────
    zip_path = out / f"{model_name}_production_pack.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname, content in files.items():
            zf.writestr(fname, content)

    logger.info("Production pack: %s (%d files)", zip_path, len(files))
    return str(zip_path)


# ── File content generators ────────────────────────────────────────────────────


def _build_manifest_json(model_path: str, results: dict, system_prompt: str) -> dict:
    import datetime
    return {
        "generated_by": "distill.ui.components.production_pack",
        "created_at":   datetime.datetime.now().isoformat(timespec="seconds"),
        "model_path":   model_path,
        "system_prompt": system_prompt,
        "exports": {
            k: {"output_path": v.get("output_path", ""), "success": v.get("success", False),
                "size_mb": v.get("size_mb", 0)}
            for k, v in results.items()
        },
    }


def _find_artifact(results: dict, format_key: str, fallback: str) -> str:
    if format_key in results:
        p = results[format_key].get("output_path", "")
        if p:
            return p
    return fallback


# ── Gradio component ───────────────────────────────────────────────────────────

class ProductionPack:
    """Gradio panel for generating and downloading a production deployment pack."""

    def render(self) -> None:
        """Render inside the current gr.Blocks context."""
        gr.Markdown("### 📦 Production Deployment Pack")
        gr.Markdown(
            "Bundle all export formats + server configs + Docker manifest "
            "into a single ZIP for immediate deployment."
        )

        with gr.Row():
            model_path = gr.Textbox(
                label="Model Checkpoint Path",
                placeholder="/Users/Shared/llama/models/my-distilled-model",
                scale=3,
            )
            scan_btn = gr.Button("🔍 Scan", variant="secondary", scale=0)

        system_prompt = gr.Textbox(
            label="System Prompt", lines=2,
            value="You are a helpful assistant.",
        )
        with gr.Row():
            vllm_port  = gr.Number(value=8000, label="vLLM Port",    precision=0)
            llama_port = gr.Number(value=8080, label="llama.cpp Port", precision=0)

        pack_btn  = gr.Button("📦 Build Production Pack", variant="primary")
        status_md = gr.Markdown("")
        download  = gr.File(label="Download Pack", visible=False)

        def do_scan():
            try:
                from distill.ui.tabs.swarm_utils import detect_artifacts_summary
                _, paths = detect_artifacts_summary()
                return gr.update(value=paths[0] if paths else "")
            except Exception:
                return gr.update()

        def do_build(path, prompt, vp, lp):
            if not path:
                return "❌ No model path specified.", gr.update(visible=False)
            try:
                import tempfile
                tmp_dir = tempfile.mkdtemp(prefix="distill_pack_")
                zip_path = build_pack(
                    model_path=path, export_results={},
                    output_dir=tmp_dir, system_prompt=prompt,
                    vllm_port=int(vp), llama_port=int(lp),
                )
                return (
                    f"✅ Pack built: `{Path(zip_path).name}`",
                    gr.update(value=zip_path, visible=True),
                )
            except Exception as exc:
                logger.error("Production pack failed: %s", exc)
                return f"❌ {exc}", gr.update(visible=False)

        scan_btn.click(fn=do_scan, outputs=model_path)
        pack_btn.click(
            fn=do_build,
            inputs=[model_path, system_prompt, vllm_port, llama_port],
            outputs=[status_md, download],
        )
