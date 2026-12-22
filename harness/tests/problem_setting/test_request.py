# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A request's words read against a registry of trusted points, CPU only: a variant is never its base model, and a
request that names two of anything is ambiguous, never read as its first."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from problem_setting import request

TARGET = {
    "t1": {"hardware": {"gpu_name_pattern": "X", "gpu_arch": "a", "gpu_count": 8}, "frameworks": ["sglang"]}
}


def model(display: str, repo: str, frameworks=("sglang",)) -> dict:
    target = {"t1": TARGET["t1"] | {"frameworks": list(frameworks)}}
    return {
        "display_name": display,
        "family": "Toy",
        "weights": {"repo": repo},
        "concurrency": [4, 16],
        "targets": target,
    }


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """Toy-3 FP8 and FP4 (one base, two precisions), Toy-3-Lite FP8 (a variant of it), Other-2 FP8 (two frameworks)."""
    config = {
        "client": {"repo": "client", "sha": "c"},
        "workloads": [
            {
                "id": "8k1k",
                "isl": 8192,
                "osl": 1024,
                "random_range_ratio": 1.0,
                "num_prompts_per_conc": 10,
                "min_num_prompts": 100,
                "warmups_per_conc": 2,
                "dry_run_prompts_per_conc": 10,
                "seed": 0,
            }
        ],
        "models": {
            "toy3-fp8": model("Toy-3 FP8", "org/Toy-3"),
            "toy3-fp4": model("Toy-3 MXFP4", "org/Toy-3-MXFP4"),
            "toy3lite-fp8": model("Toy-3-Lite FP8", "org/Toy-3-Lite"),
        },
    }
    points = tmp_path / "points.yaml"
    points.write_text(
        yaml.safe_dump({"models": {"other2-fp8": model("Other-2 FP8", "org/Other-2", ("sglang", "vllm"))}})
    )
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({"gpus": 8}))
    monkeypatch.setattr(request.model_config, "load_config", lambda: config)
    monkeypatch.setattr(request.model_config, "recipe_path", lambda group: recipe)
    monkeypatch.setattr(request.model_config, "load_recipe", lambda group: {"gpus": 8})
    monkeypatch.setattr(request, "REPO", tmp_path)
    return points


@pytest.mark.parametrize(
    "words, status, point",
    [
        ("Toy-3 FP8 on sglang, t1, 8K in / 1K out, concurrency 16", "ready", "toy3-fp8/t1/sglang"),
        ("org/Toy-3 sglang t1 8k1k c16", "ready", "toy3-fp8/t1/sglang"),  # its weights repo's name
        ("toy3mxfp4 sglang t1 8k1k c16", "ready", "toy3-fp4/t1/sglang"),
        ("Toy-3-Lite FP8 sglang t1 8k1k c16", "ready", "toy3lite-fp8/t1/sglang"),
        ("Toy-3 Lite sglang t1 8k1k c16", "ready", "toy3lite-fp8/t1/sglang"),  # a registered variant's word
        ("Toy-3 sglang t1 8k1k c16", "ambiguous", None),  # two precisions of one base
        ("Toy-3-Max sglang t1 8k1k c16", "needs_details", None),  # a variant the registry does not hold
        ("Toy-3 Max sglang t1 8k1k c16", "no_point", None),  # the same, written apart
        ("Toy-3 Max FP8 sglang t1 8k1k c16", "no_point", None),
        ("Toy-3 FP8 TP8 sglang t1 8k1k c16", "ready", "toy3-fp8/t1/sglang"),  # a parallelism is no variant
        ("Toy-3 FP8 SGLANG T1 8k1k c16", "ready", "toy3-fp8/t1/sglang"),
        ("Toy-30 FP8 sglang t1 8k1k c16", "needs_details", None),
        ("Toy-3 FP8 and Toy-3-Lite FP8 sglang t1 8k1k c16", "ambiguous", None),
        ("Other-2 FP8 t1 8k1k c16", "needs_details", None),  # two frameworks serve it: which is not said
        ("Other-2 FP8 sglang and vllm t1 8k1k c16", "ambiguous", None),
        ("Toy-3 FP8 sglang t1 8k1k c16 and c4", "ambiguous", None),
        ("Toy-3 FP8 sglang t1 8k1k c16, AKLR on and AKLR off", "ambiguous", None),
        ("Toy-3 FP8 sglang t1 8k1k c48", "no_point", None),
    ],
)
def test_a_request_names_one_point_or_says_why_not(registry, words, status, point):
    plan = request.resolve(words, registry)
    assert plan["status"] == status, plan["why"]
    assert (plan.get("point") or {}).get("key") == point
    if status == "ambiguous":
        assert len(plan["candidates"]) >= 1 and plan["why"].startswith("the request names several")


def test_aklr_is_off_unless_the_request_says_on(registry):
    assert request.resolve("Toy-3 FP8 sglang t1 8k1k c16", registry)["mode"] == "disabled"
    assert request.resolve("Toy-3 FP8 sglang t1 8k1k c16 AKLR on", registry)["mode"] == "enabled"


def test_a_variant_the_registry_does_not_hold_is_named_in_the_refusal(registry):
    plan = request.resolve("Set problems for Toy-3 Max on sglang, t1, 8k1k, c16", registry)
    assert plan["status"] == "no_point" and "'Toy-3 Max'" in plan["why"]
    assert plan["request"]["unregistered"] == ["Toy-3 Max"]


@pytest.mark.parametrize(
    "more, forge",
    [("", True), (", problems only", False), (". Only set problems", False), (", without optimizing", False)]
    + [("，只出题", False), (" 不优化", False), (", optimize what you find", True)],
)
def test_the_executable_problems_are_taken_on_unless_the_request_wants_only_the_problems(
    registry, more, forge
):
    assert request.resolve("Toy-3 FP8 sglang t1 8k1k c16" + more, registry)["forge"] is forge
