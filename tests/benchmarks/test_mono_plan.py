# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Plan measures each group's sides from their own recipes and skips a group only when its run key matches a
complete published result."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import yaml
from mono import plan
from mono.config import DEFAULT_CONFIG, SIDES

COMMIT = "c" * 40


def run_plan(tmp_path, *extra, latest=None, out="plan", commit=COMMIT):
    argv = ["--commit", commit, "--out", str(tmp_path / out), "--run-id", "7", *extra]
    if latest is not None:
        path = tmp_path / f"{out}-latest.json"
        path.write_text(json.dumps(latest))
        argv += ["--latest", str(path)]
    assert plan.main(argv) == 0
    return json.loads((tmp_path / out / "manifest.json").read_text())


def keys(manifest):
    return {f"{g['model']['id']}/{g['target']['id']}/{g['framework']['id']}": g for g in manifest["groups"]}


def published(manifest, complete=True):
    return {
        "schema": 1,
        "groups": {key: {"run_key": g["run_key"], "complete": complete} for key, g in keys(manifest).items()},
    }


def test_every_group_plans_the_sides_it_has_recipes_for(tmp_path):
    recipes: dict[str, set[str]] = {}
    for path in (Path(DEFAULT_CONFIG).parent / "recipes").glob("*/*/*/serving.*.json"):
        _, model, side, _ = path.name.split(".")
        recipes.setdefault(f"{model}/{path.parts[-3]}/{path.parts[-2]}", set()).add(side)
    groups = keys(run_plan(tmp_path))
    assert {key: g["sides"] for key, g in groups.items()} == {
        key: [side for side in SIDES if side in sides] for key, sides in recipes.items()
    }
    assert all(g["status"] == "planned" for g in groups.values())


def test_unchanged_complete_groups_are_skipped_and_the_rest_run(tmp_path):
    first = run_plan(tmp_path, out="first")
    again = keys(run_plan(tmp_path, latest=published(first), out="again"))
    assert all(g["status"] == "skipped" for g in again.values())
    forced = keys(run_plan(tmp_path, "--force", latest=published(first), out="forced"))
    assert all(g["status"] == "planned" for g in forced.values())
    incomplete = keys(run_plan(tmp_path, latest=published(first, complete=False), out="incomplete"))
    assert all(g["status"] == "planned" for g in incomplete.values())
    newer = keys(run_plan(tmp_path, latest=published(first), out="newer", commit="d" * 40))
    assert all(g["status"] == "planned" for g in newer.values())


def test_a_change_to_either_sides_recipe_measures_only_its_group(tmp_path):
    config = tmp_path / "config"
    shutil.copytree(Path(DEFAULT_CONFIG).parent / "recipes", config / "recipes")
    shutil.copy(DEFAULT_CONFIG, config / "mono.yaml")
    first = run_plan(tmp_path, "--config", str(config / "mono.yaml"), out="first")
    recipe = config / "recipes/Kimi/mi355x/vllm/serving.kimik3-fp4.baseline.json"
    data = json.loads(recipe.read_text())
    data["points"][0]["launch"]["env"]["VLLM_ROCM_USE_AITER"] = "0"
    recipe.write_text(json.dumps(data))
    again = keys(
        run_plan(tmp_path, "--config", str(config / "mono.yaml"), latest=published(first), out="again")
    )
    assert {key for key, g in again.items() if g["status"] == "planned"} == {"kimik3-fp4/mi355x/vllm"}


def test_workflow_queue_leaves_the_allowlist_to_the_plan_job():
    workflow = yaml.safe_load(
        (Path(DEFAULT_CONFIG).parents[2] / ".github/workflows/mono-ci.yaml").read_text()
    )
    group = workflow["concurrency"]["group"]
    assert "triggering_actor" not in group and "fromJSON" not in group
    assert "github.ref != 'refs/heads/main'" in group
    assert "format('mono-branch-{0}', github.run_id)" in group
    job = workflow["jobs"]["mono"]
    assert (
        job["if"].count("'ci:mono-mi355x'") == 2 and "vars.AKLR_MONO_SCHEDULE_ENABLED == 'true'" in job["if"]
    )
    assert job["uses"] == "./.github/workflows/reusable-gpu-sweep.yaml"
    assert (job["with"]["package"], job["with"]["sweep-minutes"]) == ("mono", 540)
