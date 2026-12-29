# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Plan builds a reference only where none holds, and skips groups whose run is already published; the
accuracy.yaml config and the accuracy recipes it loads."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml
from accuracy import plan, runtime
from accuracy.model_config import (
    DEFAULT_CONFIG,
    NIAH_HEADROOM,
    flag_value,
    groups,
    load_config,
    load_recipe,
    max_model_len,
    niah_fits,
    recipe_errors,
)
from utils.files import read_json
from utils.gh import ConfigError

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
        {"gpu_runner": "aklr-gpu-mi300x"},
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
        "gpu_runner": "aklr-gpu-mi355x",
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


def test_manual_runs_need_an_allowlisted_reviewer(tmp_path):
    allowlist = tmp_path / "allowlist.yaml"
    allowlist.write_text("reviewers: [alice]\n")
    argv = ["--commit", COMMIT, "--out", str(tmp_path / "plan"), "--allowlist", str(allowlist)]
    assert plan.main([*argv, "--manual-actor", "mallory", "--manual-ref", "refs/heads/main"]) == 1
    assert plan.main([*argv, "--manual-actor", "alice", "--manual-ref", "refs/heads/main"]) == 0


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


def test_a_labeled_pr_from_this_repository_starts_the_workflow_and_never_publishes():
    workflow = accuracy_workflow()
    assert workflow["name"] == "AKLR-accuracy-ci"
    assert workflow[True]["pull_request"] == {
        "branches": ["main"],
        "types": ["opened", "synchronize", "reopened", "labeled"],
    }
    gate = workflow["jobs"]["plan"]["if"]
    assert "github.event.pull_request.head.repo.full_name == github.repository" in gate
    assert gate.count("'ci:accuracy-mi355x'") == 2
    assert "vars.AKLR_ACCURACY_SCHEDULE_ENABLED == 'true'" in gate
    assert "needs.schedule-gate.outputs.due == 'true'" in gate
    assert workflow[True]["schedule"] == [{"cron": "47 * * * *"}]
    cron = next(step for step in workflow["jobs"]["schedule-gate"]["steps"] if step.get("id") == "cron")
    assert cron["env"]["SCHEDULE_CRON"] == "${{ vars.AKLR_ACCURACY_SCHEDULE_CRON }}"
    assert (cron["env"]["SCHEDULE_DEFAULT"], cron["env"]["SCHEDULE_TICK_MINUTE"]) == ("47 4 * * *", "47")
    resolve = next(step for step in workflow["jobs"]["plan"]["steps"] if step.get("id") == "resolve")
    assert (
        '--mode "$MODE"' in resolve["run"] and '--pr-comments "$RUNNER_TEMP/$PR_COMMENTS"' in resolve["run"]
    )
    publish = workflow["jobs"]["publish"]["if"]
    assert "github.ref == 'refs/heads/main'" in publish and "pull_request" not in publish


def test_workflow_queue_leaves_the_allowlist_to_the_plan_job():
    concurrency = accuracy_workflow()["concurrency"]
    assert "triggering_actor" not in concurrency["group"] and "fromJSON" not in concurrency["group"]
    assert "github.ref != 'refs/heads/main'" in concurrency["group"]
    assert "format('accuracy-pr-{0}', github.event.pull_request.number)" in concurrency["group"]
    assert "format('accuracy-refused-{0}', github.run_id)" in concurrency["group"]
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


def glm_fp8():
    return next(g for g in groups(load_config()) if g["model"]["id"] == "glm52-fp8")


def test_the_shipped_config_and_recipes_load():
    config = load_config()
    assert [g["model"]["id"] for g in groups(config)] == ["glm52-fp4", "glm52-fp8"]
    for group in groups(config):
        recipe = load_recipe(group)
        assert niah_fits(
            max(config["suites"]["niah"]["lengths"]), max_model_len(recipe, group["framework"]["id"])
        )


def test_recipes_never_simulate_acceptance_or_load_dummy_weights():
    group = glm_fp8()
    recipe = load_recipe(group)
    simulated = copy.deepcopy(recipe)
    simulated["launch"]["env"]["SGLANG_SIMULATE_ACC_LEN"] = "2.3"
    assert any("synthetic or simulated" in e for e in recipe_errors(simulated, group))
    dummy = copy.deepcopy(recipe)
    dummy["launch"]["command"] += ["--load-format", "dummy"]
    assert any("synthetic or simulated" in e for e in recipe_errors(dummy, group))


@pytest.mark.parametrize(
    "edit, error",
    [
        (lambda r: r["launch"]["command"].remove("${ACC_PORT}"), "${ACC_PORT} once"),
        (lambda r: r.update(gpus=4), "gpus must equal"),
        (lambda r: r["launch"]["command"].remove("--context-length"), "--context-length <tokens>"),
        (lambda r: r["runtime"].pop("suite_timeout_s"), "suite_timeout_s"),
        (lambda r: r["launch"]["command"].append("${E2E_PORT}"), "unknown placeholders"),
    ],
)
def test_recipe_rules(edit, error):
    group = glm_fp8()
    recipe = copy.deepcopy(load_recipe(group))
    edit(recipe)
    assert any(error in problem for problem in recipe_errors(recipe, group))


def test_flag_values_read_both_spellings_and_refuse_repeats():
    assert flag_value(["--tp", "8"], ("--tp",)) == "8"
    assert flag_value(["--tp=8"], ("--tp",)) == "8"
    assert flag_value(["x"], ("--tp",)) is None
    with pytest.raises(ConfigError):
        flag_value(["--tp", "8", "--tp-size", "8"], ("--tp", "--tp-size"))


def test_a_niah_length_needs_headroom_above_it_in_the_context():
    assert not niah_fits(131072, 131072)
    assert niah_fits(131072, 131072 + NIAH_HEADROOM)


@pytest.mark.parametrize(
    "edit, error",
    [
        (lambda c: c["reference"].update(repeats=1), "reference.repeats"),
        (lambda c: c["suites"]["niah"].update(lengths=[32768, 8192]), "ascending"),
        (lambda c: c["suites"]["gsm8k"]["dataset"].update(revision="main"), "40-hex revision"),
        (lambda c: c["client"]["lm_eval"].update(sha="v0.4"), "40-hex sha"),
        (lambda c: c["client"].update(packages=["nltk>=3.9"]), "name==version pins"),
        (lambda c: c["client"]["nltk_data"].update(sha="gh-pages"), "punkt_tab's sha256"),
        (lambda c: c["suites"].pop("niah"), "exactly gsm8k, niah"),
        (lambda c: c["models"]["glm52-fp8"].update(concurrency=[48]), "concurrency"),
    ],
)
def test_config_rules(tmp_path, edit, error):
    config = yaml.safe_load(DEFAULT_CONFIG.read_text())
    edit(config)
    path = tmp_path / "accuracy.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ConfigError, match=error.replace(".", r"\.")):
        load_config(path)
