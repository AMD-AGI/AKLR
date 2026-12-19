# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Plan builds a reference only where none holds, and skips groups whose run is already published."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from accuracy import plan, runtime
from accuracy.model_config import DEFAULT_CONFIG
from utils.files import read_json

COMMIT = "c" * 40
GLM = "glm52-fp8/mi355x/sglang"


def run_plan(tmp_path, *extra, latest=None, out="plan", commit=COMMIT):
    argv = ["--commit", commit, "--out", str(tmp_path / out), "--run-id", "7", *extra]
    if latest is not None:
        path = tmp_path / f"{out}-latest.json"
        path.write_text(json.dumps(latest))
        argv += ["--latest", str(path)]
    assert plan.main(argv) == 0
    return read_json(tmp_path / out / "manifest.json")


def by_key(manifest):
    return {f"{g['model']['id']}/{g['target']['id']}/{g['framework']['id']}": g for g in manifest["groups"]}


def published(manifest, *, complete=True, reference=True, reference_complete=True):
    groups = {}
    for key, group in by_key(manifest).items():
        entry = {"run_key": group["run_key"], "complete": complete}
        if reference:
            entry["reference"] = {"key": group["reference_key"], "complete": reference_complete}
        groups[key] = entry
    return {"schema": 1, "groups": groups}


def names(group):
    return [(p["name"], p["mode"], p["repeats"]) for p in group["phases"]]


REFERENCE_THEN_DAILY = [("reference", "disabled", 3), ("daily", "enabled", 1)]
DAILY = [("daily", "enabled", 1)]


def test_without_a_reference_auto_builds_one_before_daily(tmp_path):
    manifest = run_plan(tmp_path)
    groups = by_key(manifest)
    assert {"glm52-fp4/mi355x/sglang", GLM} <= groups.keys()
    assert all(g["status"] == "planned" and names(g) == REFERENCE_THEN_DAILY for g in groups.values())
    spec = read_json(tmp_path / "plan/models/glm52-fp8/targets/mi355x/frameworks/sglang/plan.json")
    assert spec["reference"] is None and spec["aklr_sha"] == COMMIT
    assert spec["max_model_len"] == 132096 and spec["recipe_path"].endswith("accuracy.glm52-fp8.json")
    assert spec["image"]["run"].split("@")[1].startswith("sha256:")


def test_a_holding_reference_is_reused_and_only_daily_runs(tmp_path):
    first = run_plan(tmp_path, out="first")
    again = run_plan(tmp_path, latest=published(first, complete=False), out="again", commit="d" * 40)
    assert all(names(g) == DAILY for g in again["groups"])
    spec = read_json(tmp_path / "again/models/glm52-fp8/targets/mi355x/frameworks/sglang/plan.json")
    assert spec["reference"]["key"] == by_key(first)[GLM]["reference_key"]


def test_an_incomplete_or_stale_reference_is_rebuilt(tmp_path):
    first = run_plan(tmp_path, out="first")
    incomplete = run_plan(tmp_path, latest=published(first, reference_complete=False), out="incomplete")
    assert all(names(g) == REFERENCE_THEN_DAILY for g in incomplete["groups"])
    stale = published(first)
    stale["groups"][GLM]["reference"]["key"] = "stale"
    again = run_plan(tmp_path, latest=stale, out="again", commit="d" * 40)
    assert names(by_key(again)[GLM]) == REFERENCE_THEN_DAILY
    assert all(names(g) == DAILY for key, g in by_key(again).items() if key != GLM)


def test_daily_mode_never_builds_and_reference_mode_always_rebuilds(tmp_path):
    daily = run_plan(tmp_path, "--mode", "daily", out="daily")
    assert all(names(g) == DAILY for g in daily["groups"])
    rebuilt = run_plan(tmp_path, "--mode", "reference", latest=published(daily), out="rebuilt")
    assert all(g["status"] == "planned" and names(g) == REFERENCE_THEN_DAILY for g in rebuilt["groups"])


def test_a_published_complete_run_is_skipped_unless_forced(tmp_path):
    first = run_plan(tmp_path, out="first")
    again = run_plan(tmp_path, latest=published(first), out="again")
    assert {g["status"] for g in again["groups"]} == {"skipped"}
    assert not (tmp_path / "again/models").exists()
    forced = run_plan(tmp_path, "--force", latest=published(first), out="forced")
    assert {g["status"] for g in forced["groups"]} == {"planned"}
    incomplete = run_plan(tmp_path, latest=published(first, complete=False), out="incomplete")
    assert {g["status"] for g in incomplete["groups"]} == {"planned"}


def test_the_reference_key_ignores_the_aklr_commit_and_the_run_key_does_not(tmp_path):
    first = by_key(run_plan(tmp_path, out="first"))[GLM]
    other = by_key(run_plan(tmp_path, out="other", commit="d" * 40))[GLM]
    assert first["reference_key"] == other["reference_key"]
    assert first["run_key"] != other["run_key"]


@pytest.mark.parametrize(
    "change",
    [
        {"gpu_runner": "aklr-safe"},
        {"image": "example.invalid/x@sha256:" + "e" * 64},
        {"recipe": {"launch": {"command": ["other"]}}},
        {"group": {"weights": {"revision": "0" * 40}, "concurrency": 48}},
        {"group": {"weights": {"revision": "2" * 40}, "concurrency": 64}},
        {"config": {"suites": {"gsm8k": {"num_fewshot": 8}}, "client": {}, "reference": {}}},
        {"config": {"suites": {}, "client": {"lm_eval": "f" * 40}, "reference": {}}},
        {"config": {"suites": {}, "client": {}, "reference": {"repeats": 5}}},
        {"aiter": "1" * 40},
    ],
    ids=["gpu_runner", "image", "recipe", "weights", "concurrency", "suites", "client", "reference", "aiter"],
)
def test_the_reference_key_changes_with_every_input(change):
    base = {
        "gpu_runner": "aklr-gpu",
        "image": "example.invalid/x@sha256:" + "a" * 64,
        "recipe": {"launch": {"command": ["sglang"]}},
        "group": {"weights": {"revision": "2" * 40}, "concurrency": 48},
        "config": {"suites": {}, "client": {}, "reference": {}},
    }
    assert plan.reference_key(**base) != plan.reference_key(**{**base, **change})


def test_stack_aiter_enters_the_reference_key_only_for_a_recipe_on_it(tmp_path, monkeypatch):
    """A recipe on stack.json's AITER installs its commit over the image's, with AKLR off too."""
    real = plan.load_recipe

    def keys(out, aiter, commit):
        monkeypatch.setattr(plan, "load_recipe", lambda group: {**real(group), "aiter": aiter})
        monkeypatch.setattr(plan.ci_image, "stack_aiter", lambda: commit)
        return by_key(run_plan(tmp_path, "--models", "glm52-fp8", out=out))[GLM]["reference_key"]

    assert keys("image-1", "image", "1" * 40) == keys("image-2", "image", "2" * 40)
    assert keys("stack-1", "stack", "1" * 40) != keys("stack-2", "stack", "2" * 40)
    assert keys("stack-1b", "stack", "1" * 40) != keys("image-1b", "image", "1" * 40)


def test_a_missing_recipe_fails_only_its_group(tmp_path, monkeypatch):
    real = plan.load_recipe

    def load(group):
        if group["model"]["id"] == "glm52-fp8":
            raise FileNotFoundError("no recipe")
        return real(group)

    monkeypatch.setattr(plan, "load_recipe", load)
    failed = [g for g in run_plan(tmp_path)["groups"] if g["status"] != "planned"]
    assert [(g["model"]["id"], g["status"]) for g in failed] == [("glm52-fp8", "resolve-failed")]
    assert "no recipe" in failed[0]["error"]


@pytest.mark.parametrize(
    ("actor", "ref", "code"),
    [
        ("mallory", "refs/heads/main", 1),
        ("alice", "refs/heads/main", 0),
        # A branch other than main is planned too; it never publishes. A tag is not a branch.
        ("alice", "refs/heads/feature", 0),
        ("alice", "refs/tags/v1", 1),
    ],
)
def test_manual_runs_need_an_allowlisted_reviewer(tmp_path, actor, ref, code):
    allowlist = tmp_path / "allowlist.yaml"
    allowlist.write_text("reviewers: [alice]\n")
    argv = ["--commit", COMMIT, "--out", str(tmp_path / "plan"), "--allowlist", str(allowlist)]
    assert plan.main([*argv, "--manual-actor", actor, "--manual-ref", ref]) == code


def run_pr(tmp_path, comments, out="plan"):
    allowlist = tmp_path / "allowlist.yaml"
    allowlist.write_text("reviewers: [alice, bob]\n")
    path = tmp_path / f"{out}-comments.json"
    path.write_text(json.dumps(comments))
    argv = ["--commit", COMMIT, "--out", str(tmp_path / out), "--run-id", "7", "--force"]
    return plan.main([*argv, "--pr-comments", str(path), "--allowlist", str(allowlist)])


def test_the_latest_reviewer_comment_selects_the_pr_models(tmp_path):
    comments = [
        {"user": "alice", "body": "/accuracy-mi355x all"},
        {"user": "BOB", "body": "/accuracy-mi355x GLM52-FP8, missing"},
        {"user": "mallory", "body": "/accuracy-mi355x glm52-fp4"},
        {"user": "alice", "body": "/e2e-perf-mi355x glm52-fp4"},
    ]
    assert run_pr(tmp_path, comments) == 0
    manifest = read_json(tmp_path / "plan/manifest.json")
    assert [g["model"]["id"] for g in manifest["groups"]] == ["glm52-fp8"]


@pytest.mark.parametrize(
    "comments",
    [
        [],
        [{"user": "mallory", "body": "/accuracy-mi355x all"}],
        [{"user": "alice", "body": "/e2e-perf-mi355x all"}],
    ],
    ids=["none", "outsider", "e2e-command"],
)
def test_a_pr_run_needs_an_allowlisted_reviewers_request(tmp_path, capsys, comments):
    assert run_pr(tmp_path, comments) == 1
    assert not (tmp_path / "plan").exists()
    assert "No accuracy reviewer has authorized this PR" in capsys.readouterr().err


def accuracy_workflow():
    return yaml.safe_load(
        (Path(DEFAULT_CONFIG).parents[2] / ".github/workflows/accuracy-ci.yaml").read_text()
    )


def sweep_workflow():
    """The jobs every GPU sweep CI calls: github and its event inputs are the caller's."""
    return yaml.safe_load(
        (Path(DEFAULT_CONFIG).parents[2] / ".github/workflows/reusable-gpu-sweep.yaml").read_text()
    )


def benchmark_workflow():
    """One group's sweep, which reusable-gpu-sweep.yaml calls per group."""
    return yaml.safe_load(
        (Path(DEFAULT_CONFIG).parents[2] / ".github/workflows/reusable-gpu-benchmark.yaml").read_text()
    )


def test_a_labeled_pr_from_this_repository_starts_the_workflow_and_never_publishes():
    workflow = accuracy_workflow()
    assert workflow["name"] == "AKLR-accuracy-ci"
    assert workflow[True]["pull_request"] == {
        "branches": ["main"],
        "types": ["opened", "synchronize", "reopened", "labeled"],
    }
    job = workflow["jobs"]["accuracy"]
    gate = job["if"]
    assert "github.event.pull_request.head.repo.full_name == github.repository" in gate
    assert gate.count("'ci:accuracy-mi355x'") == 2
    assert "vars.AKLR_ACCURACY_SCHEDULE_ENABLED == 'true'" in gate
    assert workflow[True]["schedule"] == [{"cron": "47 * * * *"}]
    assert job["uses"] == "./.github/workflows/reusable-gpu-sweep.yaml" and "secrets" not in job
    assert job["with"] == {
        "package": "accuracy",
        "schedule-cron": "${{ vars.AKLR_ACCURACY_SCHEDULE_CRON }}",
        "schedule-default": "47 4 * * *",
        "schedule-tick-minute": "47",
        "max-parallel": 1,
        "sweep-timeout-minutes": 1500,
        "sweep-minutes": 1380,
    }
    shared = sweep_workflow()
    assert "needs.schedule-gate.outputs.due == 'true'" in shared["jobs"]["plan"]["if"]
    steps = shared["jobs"]["plan"]["steps"]
    resolve = next(step for step in steps if step.get("id") == "resolve")
    assert resolve["env"]["GPU_RUNNER"] == "${{ env.PACKAGE != 'mono' && 'aklr-safe' || '' }}"
    assert (
        '--mode "$MODE"' in resolve["run"] and '--pr-comments "$RUNNER_TEMP/$PR_COMMENTS"' in resolve["run"]
    )
    # A manual run's mode; scheduled and PR runs take the plan's default, auto.
    assert resolve["env"]["MODE"] == "${{ github.event.inputs.mode }}"
    assert workflow[True]["workflow_dispatch"]["inputs"]["mode"]["default"] == "auto"
    sweep = shared["jobs"]["sweep"]
    assert sweep["uses"] == "./.github/workflows/reusable-gpu-benchmark.yaml"
    # aklr-gpu-<target> (aklr-gpu-mi355x for mi355x) runs each group in its framework's stack.json image.
    assert (sweep["with"]["runner"], sweep["with"]["role"]) == (
        "aklr-gpu-${{ matrix.target }}",
        "${{ matrix.framework }}",
    )
    assert sweep["with"]["image"] == "${{ fromJSON(needs.plan.outputs.images)[matrix.framework] }}"
    stack = next(step for step in shared["jobs"]["plan"]["steps"] if step.get("id") == "stack")
    assert "image.ci_images()" in stack["run"]
    # No runner setup secret reaches the GPU job.
    assert "secrets" not in sweep and "secrets." not in str(benchmark_workflow())
    benchmark = benchmark_workflow()["jobs"]["benchmark"]
    assert benchmark["runs-on"] == "${{ inputs.runner }}"
    assert benchmark["container"]["image"] == "${{ inputs.image }}"
    assert benchmark["container"]["volumes"] == ["/mnt/hf_cache:/mnt/hf_cache:ro"]
    # Artifact actions run in the job container: its RUNNER_TEMP, not runner.temp, the host's.
    assert "runner.temp" not in str(benchmark)
    run = next(step for step in benchmark["steps"] if step.get("id") == "sweep")
    assert run["env"]["IMAGE"] == "${{ inputs.image }}" and '$image != "$IMAGE"' in run["run"]
    publish = shared["jobs"]["publish"]
    assert "github.ref == 'refs/heads/main'" in publish["if"] and "pull_request" not in publish["if"]
    # Accuracy publishes as its own bot; e2e and mono share e2e-perf's.
    assert publish["environment"] == "${{ inputs.package == 'accuracy' && 'accuracy' || 'e2e-perf' }}-bot"


def test_workflow_queue_leaves_the_allowlist_to_the_plan_job():
    concurrency = accuracy_workflow()["concurrency"]
    assert "triggering_actor" not in concurrency["group"] and "fromJSON" not in concurrency["group"]
    assert "github.ref != 'refs/heads/main'" in concurrency["group"]
    assert "format('accuracy-pr-{0}', github.event.pull_request.number)" in concurrency["group"]
    assert "format('accuracy-branch-{0}', github.run_id)" in concurrency["group"]
    assert concurrency["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"


def test_a_sweep_refuses_a_checkout_other_than_the_planned_commit(tmp_path, monkeypatch):
    """The results carry the plan's run key, which names its commit; another checkout's scores must not."""
    run_plan(tmp_path, "--models", "glm52-fp8")
    monkeypatch.setattr(runtime, "checkout_sha", lambda: "d" * 40)
    out = tmp_path / "out"
    argv = ["--plan", str(tmp_path / "plan/models/glm52-fp8/targets/mi355x/frameworks/sglang/plan.json")]
    assert (
        runtime.main([*argv, "--out", str(out), "--work", str(tmp_path / "work"), "--hub", str(tmp_path)])
        == 1
    )
    run = read_json(out / "results.json")["run"]
    assert run["aklr_sha"] == "d" * 40 and f"not the planned commit {COMMIT}" in run["error"]
