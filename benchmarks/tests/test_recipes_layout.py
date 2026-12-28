# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The recipes' layout: every file under a benchmark's recipes/ is one its configuration names, and each named
there is on disk."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml
from utils import recipes

TARGETS = {"mi355x": {}, "mi300x": {}}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A copy of the benchmarks' configurations and recipes."""
    for layout in recipes.LAYOUTS:
        source = recipes.BENCHMARKS / layout.directory
        for name in layout.configs:
            (tmp_path / layout.directory).mkdir(exist_ok=True)
            shutil.copy(source / name, tmp_path / layout.directory / name)
        shutil.copytree(source / "recipes", tmp_path / layout.directory / "recipes")
    return tmp_path


def test_the_recipes_are_laid_out_as_their_configurations_name_them():
    assert recipes.layout_errors() == []


def test_a_recipe_no_model_names_is_an_error(root):
    orphan = root / "e2e_perf/recipes/DeepSeek/mi355x/sglang/serving.dsv4pro-fp4.json"
    orphan.write_text("{}\n")
    stray = root / "agentx/recipes/notes.md"
    stray.write_text("\n")
    assert recipes.layout_errors(root, TARGETS) == [
        "e2e_perf/recipes/DeepSeek/mi355x/sglang/serving.dsv4pro-fp4.json: no model of e2e.yaml or "
        "problem_points.yaml names it",
        "agentx/recipes/notes.md: no model of agentx.yaml names it",
    ]


def test_a_problem_point_names_its_recipe():
    """glm53-fp8 is served for set-problems requests only: problem_points.yaml names its recipe, not e2e.yaml."""
    named, _ = recipes.named(recipes.LAYOUTS[0], recipes.BENCHMARKS, TARGETS)
    assert named[Path("GLM/mi355x/sglang/serving.glm53-fp8.json")] is True


def test_a_named_recipe_missing_is_an_error_but_a_mono_baseline(root):
    (root / "accuracy/recipes/GLM/mi355x/sglang/accuracy.glm52-fp8.json").unlink()
    (root / "mono/recipes/GLM/mi355x/sglang/serving.glm52-fp8.baseline.json").unlink()
    assert recipes.layout_errors(root, TARGETS) == [
        "accuracy/recipes/GLM/mi355x/sglang/accuracy.glm52-fp8.json: missing; accuracy.yaml names it"
    ]


def test_a_target_or_framework_out_of_place_is_an_error(root):
    path = root / "accuracy/accuracy.yaml"
    config = yaml.safe_load(path.read_text())
    target = config["models"]["glm52-fp8"]["targets"].pop("mi355x")
    config["models"]["glm52-fp8"]["targets"]["mi999x"] = {**target, "frameworks": ["trt"]}
    path.write_text(yaml.safe_dump(config))
    errors = recipes.layout_errors(root, TARGETS)
    where = "accuracy/accuracy.yaml: models.glm52-fp8.targets.mi999x"
    assert errors[:2] == [
        f"{where}: no target of targets.yaml (mi355x, mi300x)",
        f"{where}: framework 'trt' is none of sglang, vllm",
    ]
    assert (
        "accuracy/recipes/GLM/mi355x/sglang/accuracy.glm52-fp8.json: no model of accuracy.yaml names it"
        in errors
    )
