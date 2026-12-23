# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The loaders' side of a pruned model, with the loaders: run where transformers and SGLang are importable
(skipped elsewhere), on a CPU. What each framework builds from the pruned config, and the names it loads by, against
the tensors the pruned checkpoint holds: the 4-layer Qwen3.5-35B-A3B as the recipe cuts it from the published
model's config and tensor table (tests/benchmarks/rl_e2e/fixtures/pruned_models/). No weight is read: a missing,
unexpected or misshapen tensor is what a load fails on, and that is what is compared. A server starting on the
checkpoint, and Megatron converting it through Miles's bridge, are a GPU's to show
(runners/run_miles_pruned_smoke.sh)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3] / "benchmarks" / "rl_e2e"
from rl_e2e import prune_model as pm

FULL = Path(__file__).resolve().parent / "fixtures" / "pruned_models" / "Qwen3.5-35B-A3B"
RECIPE = REPO / "recipes" / "pruned_models" / "qwen35_35b_a3b_4layer.yaml"


@pytest.fixture(scope="module")
def planned() -> dict:
    recipe = pm.load_recipe(RECIPE)
    manifest = json.loads((FULL / "manifest.json").read_text())
    plan = pm.plan(recipe, json.loads((FULL / "config.json").read_text()), manifest)
    plan["held"] = {new: (manifest[src]["dtype"], tuple(shape)) for new, src, shape in plan["tensors"]}
    return plan


@pytest.fixture(scope="module")
def config_dir(planned, tmp_path_factory) -> Path:
    directory = tmp_path_factory.mktemp("pruned")
    (directory / "config.json").write_text(json.dumps(planned["config"]))
    return directory


def test_transformers_builds_four_layers_whose_parameters_are_the_checkpoints_tensors(planned, config_dir):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.AutoConfig.from_pretrained(config_dir)
    assert config.text_config.num_hidden_layers == 4
    assert list(config.text_config.layer_types) == ["linear_attention"] * 3 + ["full_attention"]
    architecture = getattr(transformers, planned["config"]["architectures"][0], None)
    if architecture is None:
        pytest.skip(f"this transformers has no {planned['config']['architectures'][0]}")
    # on the meta device: every parameter with its shape, and nothing allocated
    with torch.device("meta"):
        model = architecture(config)
    wanted = {name: tuple(parameter.shape) for name, parameter in model.state_dict().items()}
    held = {name: shape for name, (_dtype, shape) in planned["held"].items()}
    assert sorted(set(wanted) - set(held)) == [], "parameters the model has and the checkpoint does not"
    assert sorted(set(held) - set(wanted)) == [], "tensors the checkpoint has and the model does not"
    assert {name for name in wanted if wanted[name] != held[name]} == set()
    layers = model.model.language_model.layers
    assert [hasattr(layer, "linear_attn") for layer in layers] == [True, True, True, False]


def test_sglang_types_the_four_layers_as_the_pruned_config_lists_them(planned):
    """SGLang derives the layer types from full_attention_interval, not from layer_types: both must say 3 + 1."""
    Qwen3NextConfig = pytest.importorskip("sglang.srt.configs.qwen3_next").Qwen3NextConfig

    text = {k: v for k, v in planned["config"]["text_config"].items() if k != "model_type"}
    config = Qwen3NextConfig(**text)
    assert list(config.layers_block_type) == ["linear_attention"] * 3 + ["attention"]
    assert (
        config.hidden_size,
        config.linear_num_value_heads,
        config.linear_num_key_heads,
        config.num_experts,
    ) == (2048, 32, 16, 256)
    # and the weights SGLang's loader walks are the checkpoint's: it skips the multi-token-prediction block the
    # recipe drops, by the same word
    assert not any("mtp" in name for name in planned["held"])
