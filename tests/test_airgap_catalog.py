"""One catalog feeds every airgap script; the HF filenames come from infra.artifacts."""
from __future__ import annotations

from distill.compute.orchestration import airgap, airgap_catalog as cat, cache_datasets, cache_models
from distill.compute.training.backends import mlx_lora


def test_every_script_uses_the_catalog_lists():
    assert airgap.OPEN_MODELS is cat.OPEN_MODELS and airgap.LLAMA_MODELS is cat.LLAMA_MODELS
    assert airgap.DATASETS is cat.DATASETS and airgap.BENCH_MODELS is cat.BENCH_MODELS
    assert cache_models._DEFAULT_MODELS == [*cat.LLAMA_MODELS, *cat.BENCH_MODELS]
    assert cache_datasets._FALLBACK_DATASETS[0] == (cat.ALPACA_DATASET, None)


def test_mlx_bundle_paths_follow_the_convert_map():
    assert set(mlx_lora._MLX_LOCAL_PATHS) == set(cat.MLX_CONVERT_MAP)
    for model, short in cat.MLX_CONVERT_MAP.items():
        assert mlx_lora._MLX_LOCAL_PATHS[model] == f"{cat.MLX_BUNDLE_DIR}/{short}"


def test_every_catalog_model_can_be_bundled_as_mlx():
    assert set(cat.OPEN_MODELS + cat.LLAMA_MODELS) <= set(cat.MLX_CONVERT_MAP)


def test_hub_folder_matches_the_hf_cache_layout():
    from distill.infra.paths import hub_dir_name
    for m in cat.OPEN_MODELS + cat.LLAMA_MODELS:
        assert f"models--{cat.hub_folder(m)}" == hub_dir_name(m)
