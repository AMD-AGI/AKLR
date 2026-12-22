# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""An AgentX recipe point from an InferenceX lane's point (``fuse_kernel daily-recipe --agentx-points``), with a
stand-in for InferenceX's planner. CPU only."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "harness/scripts"))
sys.path.insert(1, str(ROOT / "benchmarks"))
from agentx import serving_config  # noqa: E402
from fuse_kernel import agentx_recipe  # noqa: E402


def point(kv: str, benchmark_env: dict) -> dict:
    """The recipe point for c8 of a TP4 lane; InferenceX's binding writes GPU_COUNT into benchmark.env."""
    environment = {"CONC": "8", "TP": "4", "MODEL_PREFIX": "example", "KV_OFFLOADING": kv, "GPU_COUNT": "4"}
    recipe = {
        "roles": {"agg": {"args": {}, "env": {}}},
        "benchmark": {"env": {"CONC": "8", "GPU_COUNT": "4", **benchmark_env}},
    }
    infx = SimpleNamespace(
        variant=lambda row: ("override", recipe),
        environment=lambda row: environment,
        build_overrides=lambda recipe, framework, environment: [],
        spec_parameters=lambda agg, framework: {},
        speculation=None,
    )
    row = {"conc": 8, "tp": 4, "ep": 1, "kv-offloading": kv, "spec-decoding": "mtp"}
    entry = {"framework": "sglang", "model": "example/model", "model-prefix": "example"}
    return agentx_recipe.point(infx, entry, row, SimpleNamespace(real_acceptance=False))


def test_plan_owned_keys_are_left_to_plan():
    assert agentx_recipe.PLAN_OWNED == serving_config.RUN_CLIENT_ENV
    made = point("none", {"WEKA_LOADER_OVERRIDE": "x"})
    assert not set(serving_config.RUN_CLIENT_ENV) & set(made["client_env"])
    assert made["gpus"] == 4


def test_a_dram_point_without_a_host_pool_is_refused():
    assert point("dram", {"KV_OFFLOAD_DRAM_SIZE": "766GB"})["client_env"]["KV_OFFLOAD_DRAM_SIZE"] == "766GB"
    with pytest.raises(SystemExit, match=r"declares no host pool \(KV_OFFLOAD_DRAM_SIZE\) for c8"):
        point("dram", {})


@pytest.mark.parametrize("kv", ["nvme", "dram-nvme"])
def test_offload_beyond_dram_is_refused(kv):
    with pytest.raises(SystemExit, match=f"offloads KV to {kv}; AgentX recipes take none or dram only"):
        point(kv, {"KV_OFFLOAD_DRAM_SIZE": "64GB"})
