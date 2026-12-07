# SPDX-License-Identifier: MIT
"""Plan skips a group only when its run key matches a complete published result."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path

import pytest
import yaml
from e2e_perf import client, launcher, plan
from e2e_perf.model_config import DEFAULT_CONFIG, groups, load_config, load_recipe, recipe_path
from e2e_perf.runtime import cache_writes, late_compiles, server_env, switches
from e2e_perf.utils import read_into_page_cache, read_json
from perf_utils.gh import ConfigError, load_reviewers

COMMIT = "c" * 40


def run_plan(tmp_path, *extra, latest=None, out="plan"):
    argv = ["--commit", COMMIT, "--out", str(tmp_path / out), "--run-id", "7", *extra]
    if latest is not None:
        path = tmp_path / "latest.json"
        path.write_text(json.dumps(latest))
        argv += ["--latest", str(path)]
    assert plan.main(argv) == 0
    return read_json(tmp_path / out / "manifest.json")


def published(manifest, complete=True):
    groups = {
        f"{g['model']['id']}/{g['target']['id']}/{g['framework']['id']}": {
            "run_key": g["run_key"],
            "complete": complete,
        }
        for g in manifest["groups"]
    }
    return {"schema": 1, "groups": groups}


def test_muse_is_planned_on_vllm(tmp_path):
    manifest = run_plan(tmp_path, "--models", "musespark-fp4", "--frameworks", "vllm")
    (group,) = manifest["groups"]
    assert group["status"] == "planned"
    assert group["framework"]["id"] == "vllm" and group["gpus"] == 8


def test_without_published_results_every_group_is_planned(tmp_path):
    manifest = run_plan(tmp_path)
    groups = {g["model"]["id"]: g for g in manifest["groups"]}
    assert {"glm52-fp4", "glm52-fp8", "musespark-fp4"} <= groups.keys()
    assert all(g["status"] == "planned" for g in manifest["groups"])
    spec = read_json(tmp_path / "plan/models/glm52-fp8/targets/mi355x/frameworks/sglang/plan.json")
    assert spec["model"]["id"] == "glm52-fp8" and spec["image"]["run"].split("@")[1].startswith("sha256:")
    assert spec["aklr_sha"] == COMMIT and spec["run_key"] == groups["glm52-fp8"]["run_key"]


def test_unchanged_complete_groups_are_skipped_and_force_runs_them(tmp_path):
    first = run_plan(tmp_path, out="first")
    again = run_plan(tmp_path, latest=published(first), out="again")
    assert {g["status"] for g in again["groups"]} == {"skipped"}
    assert not (tmp_path / "again/models").exists()
    forced = run_plan(tmp_path, "--force", latest=published(first), out="forced")
    assert {g["status"] for g in forced["groups"]} == {"planned"}


def test_an_incomplete_published_result_runs_again(tmp_path):
    first = run_plan(tmp_path, out="first")
    again = run_plan(tmp_path, latest=published(first, complete=False), out="again")
    assert {g["status"] for g in again["groups"]} == {"planned"}


def test_only_the_changed_group_runs(tmp_path):
    first = run_plan(tmp_path, out="first")
    latest = published(first)
    latest["groups"]["glm52-fp8/mi355x/sglang"]["run_key"] = "stale"
    again = run_plan(tmp_path, latest=latest, out="again")
    for group in again["groups"]:
        assert group["status"] == ("planned" if group["model"]["id"] == "glm52-fp8" else "skipped")


@pytest.mark.parametrize(
    "change",
    [
        {"aklr_sha": "d" * 40},
        {"gpu_runner": "aklr-safe"},
        {"image": "example.invalid/x@sha256:" + "e" * 64},
        {"recipe": {"launch": {"command": ["other"]}}},
        {"workloads": [{"id": "8k1k", "isl": 4096}]},
        {"client": {"sha": "f" * 40}},
        {"weights": {"revision": "0" * 40}},
    ],
    ids=lambda change: next(iter(change)),
)
def test_run_key_changes_with_every_input(change):
    base = {
        "aklr_sha": COMMIT,
        "gpu_runner": "aklr-gpu",
        "image": "example.invalid/x@sha256:" + "a" * 64,
        "recipe": {"launch": {"command": ["sglang"]}},
        "workloads": [{"id": "8k1k", "isl": 8192}],
        "client": {"sha": "1" * 40},
        "weights": {"revision": "2" * 40},
    }
    assert plan.run_key(**base) != plan.run_key(**{**base, **change})


def test_a_missing_recipe_fails_only_its_group(tmp_path, monkeypatch):
    real = plan.load_recipe

    def load(group):
        if group["model"]["id"] == "glm52-fp8":
            raise FileNotFoundError("no recipe")
        return real(group)

    monkeypatch.setattr(plan, "load_recipe", load)
    manifest = run_plan(tmp_path)
    failed = [g for g in manifest["groups"] if g["status"] != "planned"]
    assert [(g["model"]["id"], g["status"]) for g in failed] == [("glm52-fp8", "resolve-failed")]
    assert "no recipe" in failed[0]["error"]


def test_kimi_k3_is_planned_on_the_stacks_aiter(tmp_path):
    """The recipe names the AITER its two modes serve on; the launcher hands it to the install script."""
    run_plan(tmp_path)
    for framework in ("vllm", "sglang"):
        spec = read_json(tmp_path / f"plan/models/kimik3-fp4/targets/mi355x/frameworks/{framework}/plan.json")
        assert spec["recipe"]["aiter"] == "stack"
    assert 'scripts/install_aklr.sh /e2e/cache "$E2E_FRAMEWORK" "$E2E_AITER"' in launcher.CONTAINER_COMMAND
    glm = read_json(tmp_path / "plan/models/glm52-fp8/targets/mi355x/frameworks/sglang/plan.json")
    assert "aiter" not in glm["recipe"]  # the image's own


def test_muse_spark_is_planned_on_the_stacks_aiter(tmp_path):
    """Muse's BF16 projections reach AKLR's kernels through aiter's provider, which the image's AITER lacks."""
    run_plan(tmp_path, "--models", "musespark-fp4")
    spec = read_json(tmp_path / "plan/models/musespark-fp4/targets/mi355x/frameworks/vllm/plan.json")
    assert spec["recipe"]["aiter"] == "stack"


@pytest.mark.parametrize(
    ("model", "repo"),
    [("minimaxm3-fp4", "amd/MiniMax-M3-MXFP4"), ("minimaxm3-fp8", "MiniMaxAI/MiniMax-M3-MXFP8")],
)
def test_minimax_m3_is_planned_on_vllm_at_tp4_on_the_stacks_aiter(tmp_path, model, repo):
    manifest = run_plan(tmp_path, "--models", model)
    (group,) = manifest["groups"]
    assert group["status"] == "planned"
    assert group["framework"]["id"] == "vllm" and group["gpus"] == 4
    spec = read_json(tmp_path / f"plan/models/{model}/targets/mi355x/frameworks/vllm/plan.json")
    assert spec["recipe"]["aiter"] == "stack" and spec["weights"]["repo"] == repo


def test_a_minimax_m3_fp8_index_cache_on_gfx950_has_the_aiter_sparse_attend():
    """vLLM 0.34.0 serves an fp8 MiniMax-M3 index cache on gfx950 only through the MSA indexer, which
    needs AITER and the shuffled KV layout; without them the server stops before it is ready."""
    for group in groups(load_config(), frameworks="vllm"):
        if group["family"] != "MiniMax" or group["hardware"]["gpu_arch"] != "gfx950":
            continue
        launch = load_recipe(group)["launch"]
        command, env = launch["command"], launch.get("env", {})
        configs = [
            json.loads(command[i + 1]) for i, arg in enumerate(command[:-1]) if arg == "--attention-config"
        ]
        if any(c.get("indexer_kv_dtype") in ("fp8", "fp8_e4m3") for c in configs):
            assert env.get("VLLM_ROCM_USE_AITER") == "1", group["model"]["id"]
            assert env.get("VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT") == "1", group["model"]["id"]


def test_a_recipes_aiter_is_the_images_or_the_stacks(tmp_path):
    group = next(g for g in groups(load_config()) if g["model"]["id"] == "kimik3-fp4")
    recipe = read_json(recipe_path(group))
    path = recipe_path(group, tmp_path)
    path.parent.mkdir(parents=True)
    for aiter, ok in (("stack", True), ("image", True), ("main", False)):
        path.write_text(json.dumps({**recipe, "aiter": aiter}))
        if ok:
            assert load_recipe(group, tmp_path)["aiter"] == aiter
        else:
            with pytest.raises(ConfigError, match="aiter must be one of image, stack"):
                load_recipe(group, tmp_path)


def test_a_recipes_image_must_be_pinned(tmp_path):
    group = next(g for g in groups(load_config()) if g["model"]["id"] == "glm52-fp8")
    recipe = read_json(recipe_path(group))
    path = recipe_path(group, tmp_path)
    path.parent.mkdir(parents=True)
    pinned = "example.invalid/x:v1@sha256:" + "a" * 64
    path.write_text(json.dumps({**recipe, "image": pinned}))
    assert load_recipe(group, tmp_path)["image"] == pinned
    path.write_text(json.dumps({**recipe, "image": "example.invalid/x:v1"}))
    with pytest.raises(ConfigError, match="image must be pinned"):
        load_recipe(group, tmp_path)


def test_a_recipes_image_replaces_the_stacks_for_its_group_only(tmp_path):
    """DeepSeek-V4.1-Flash on SGLang serves on its recipe's image; the other SGLang groups on stack.json's."""
    run_plan(tmp_path, "--frameworks", "sglang")
    frameworks = tmp_path / "plan/models/{}/targets/mi355x/frameworks/sglang/plan.json"
    dsv41 = read_json(Path(str(frameworks).format("dsv41flash-fp4-tp4")))
    glm = read_json(Path(str(frameworks).format("glm52-fp8")))
    assert dsv41["image"]["run"] == dsv41["recipe"]["image"]
    assert glm["image"]["run"] == read_json(Path(plan.ci_image.STACK))["sglang_image"]
    assert dsv41["image"]["run"] != glm["image"]["run"]


def test_only_the_enabled_mode_puts_aklr_among_aiters_providers():
    assert switches("vllm", "enabled") == {
        "AKLR_DISABLE": "0",
        "AKLR_VLLM_PLUGIN": "1",
        "AKLR_AITER_PLUGIN": "1",
    }
    assert switches("sglang", "disabled") == {
        "AKLR_DISABLE": "1",
        "AKLR_SGLANG_PLUGIN": "0",
        "AKLR_AITER_PLUGIN": "0",
    }


@pytest.mark.parametrize("mode", ["disabled", "enabled"])
def test_a_recipes_mode_env_reaches_only_its_mode_and_never_the_switches(mode):
    """mode_env picks each mode's own SGLang plugin over launch.env; the sweep's AKLR switches still win."""
    recipe = {
        "launch": {
            "env": {"SGLANG_PLUGINS": "none", "KEEP": "1"},
            "mode_env": {
                "disabled": {"SGLANG_PLUGINS": "sgl_amd_mono"},
                "enabled": {"SGLANG_PLUGINS": "aklr", "AKLR_DISABLE": "1"},
            },
        }
    }
    env = server_env(recipe, "sglang", mode, {"IMAGE": "x"})
    assert env["SGLANG_PLUGINS"] == {"disabled": "sgl_amd_mono", "enabled": "aklr"}[mode]
    assert env["KEEP"] == "1" and env["IMAGE"] == "x"
    assert env["AKLR_DISABLE"] == switches("sglang", mode)["AKLR_DISABLE"]
    without = server_env({"launch": {"env": {"SGLANG_PLUGINS": "aklr"}}}, "sglang", mode, {})
    assert without["SGLANG_PLUGINS"] == "aklr"


def test_sglang_logs_every_late_triton_compile_unless_the_recipe_says_otherwise():
    recipe = {"launch": {"env": {}}}
    assert server_env(recipe, "sglang", "enabled", {})["SGLANG_TRITON_SLOW_COMPILE_THRESHOLD_SECS"] == "0"
    assert "SGLANG_TRITON_SLOW_COMPILE_THRESHOLD_SECS" not in server_env(recipe, "vllm", "enabled", {})
    recipe["launch"]["env"]["SGLANG_TRITON_SLOW_COMPILE_THRESHOLD_SECS"] = "1"
    assert server_env(recipe, "sglang", "enabled", {})["SGLANG_TRITON_SLOW_COMPILE_THRESHOLD_SECS"] == "1"


def test_late_compiles_are_counted_in_the_warm_up_and_in_the_measured_window(tmp_path):
    """SGLang's warnings of a Triton kernel compiled or loaded after serving started, split at the client's
    measured window; a progress bar before a line on the same row still counts, lines outside the point do not."""
    log = tmp_path / "server.log"
    compiled = (
        "Triton kernel '_k' took 15.82 s to compile after serving started. Serving-time compilation can stall"
    )
    loaded = "Triton kernel '_k' device-loaded after serving started (free device mem: 0.50 GiB). Pre-load it"
    log.write_text(
        "\n".join(
            [
                f"[2026-12-07 09:00:00 TP0 PID1] {compiled}",  # before the point
                f"Capturing batches:  86%|###  | 30/35\r[2026-12-07 09:02:56 TP0 PID1] {compiled}",
                f"[2026-12-07 09:02:56 TP1 PID2] {compiled}",
                "[2026-12-07 09:03:10 TP0 PID1] Decode batch, #running-req: 1",
                f"[2026-12-07 09:04:00 TP0 PID1] {loaded}",
                f"[2026-12-07 09:09:00 TP0 PID1] {compiled}",  # after it
            ]
        )
    )
    at = lambda clock: datetime.fromisoformat(f"2026-12-07 {clock}")  # noqa: E731
    assert late_compiles(log, at("09:02:35"), at("09:03:00"), at("09:05:00")) == {"warmup": 2, "measured": 1}
    assert late_compiles(tmp_path / "missing.log", at("09:02:35"), at("09:03:00"), at("09:05:00")) == {
        "warmup": 0,
        "measured": 0,
    }


def test_kernel_cache_writes_are_counted_in_the_warm_up_and_in_the_measured_window(tmp_path):
    """A kernel a cache gains while a point runs was built then, whichever compiler built it (FlyDSL, AKLR's,
    AITER's JIT); files of every cache root, at any depth, split at the client's measured window."""
    at = lambda clock: datetime.fromisoformat(f"2026-12-07 {clock}")  # noqa: E731
    triton, flydsl = tmp_path / "triton", tmp_path / "flydsl-runtime"
    for path, clock in [
        (triton / "A" / "k.hsaco", "09:00:00"),  # before the point
        (triton / "B" / "k.hsaco", "09:02:40"),
        (flydsl / "gemm" / "m.so", "09:02:50"),
        (flydsl / "gemm" / "n.so", "09:04:00"),
        (triton / "C" / "k.hsaco", "09:09:00"),  # after it
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
        os.utime(path, (at(clock).timestamp(),) * 2)
    roots = [triton, flydsl, tmp_path / "missing"]
    assert cache_writes(roots, at("09:02:35"), at("09:03:00"), at("09:05:00")) == {"warmup": 2, "measured": 1}


def test_every_file_of_a_snapshot_is_read_through_its_links(tmp_path):
    """A hub snapshot's files are links into its blobs; an empty file and one past the read buffer count too. Every
    file with bytes comes back mapped, for the caller to keep until a server has loaded it."""
    blobs, snapshot = tmp_path / "blobs", tmp_path / "snapshots" / "rev"
    (snapshot / "assets").mkdir(parents=True)
    blobs.mkdir()
    sizes = {"model-00001.safetensors": (16 << 20) + 5, "assets/logo.png": 7, "config.json": 0}
    for number, (name, size) in enumerate(sizes.items()):
        (blobs / str(number)).write_bytes(b"x" * size)
        (snapshot / name).symlink_to(blobs / str(number))
    size, seconds, mappings = read_into_page_cache(snapshot, readers=2)
    assert size == sum(sizes.values()) and seconds >= 0
    assert sorted(len(mapping) for mapping in mappings) == [7, (16 << 20) + 5]
    for mapping in mappings:
        mapping.close()


def test_the_read_of_a_snapshot_stops_at_its_budget(tmp_path):
    """Past its budget the read returns what it has, here nothing, and leaves the rest to the server."""
    (tmp_path / "model.safetensors").write_bytes(b"x" * 1024)
    size, seconds, mappings = read_into_page_cache(tmp_path, readers=2, budget_s=0)
    assert size == 0 and seconds < 5
    for mapping in mappings:
        mapping.close()


def test_manual_runs_need_an_allowlisted_reviewer(tmp_path):
    allowlist = tmp_path / "allowlist.yaml"
    allowlist.write_text("reviewers: [alice]\n")
    argv = ["--commit", COMMIT, "--out", str(tmp_path / "plan"), "--allowlist", str(allowlist)]
    assert plan.main([*argv, "--manual-actor", "mallory", "--manual-ref", "refs/heads/main"]) == 1
    assert plan.main([*argv, "--manual-actor", "alice", "--manual-ref", "refs/heads/main"]) == 0


@pytest.mark.parametrize(
    "workloads",
    [
        {"id": "8k1k", "isl": 8192, "osl": 1024, "num_prompts_per_conc": 10},
        [],
        [{"id": "8k1k", "isl": 0, "osl": 1024, "num_prompts_per_conc": 10}],
        [
            {"id": "8k1k", "isl": 8192, "osl": 1024, "num_prompts_per_conc": 10},
            {"id": "8k1k", "isl": 102400, "osl": 1024, "num_prompts_per_conc": 10},
        ],
    ],
    ids=["mapping", "empty", "zero-isl", "repeated-id"],
)
def test_workloads_must_be_a_list_of_valid_distinct_workloads(tmp_path, workloads):
    config = yaml.safe_load(DEFAULT_CONFIG.read_text())
    config["workloads"] = workloads
    path = tmp_path / "e2e.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ConfigError):
        load_config(path)


@pytest.mark.parametrize("value", [None, -1, 1.5], ids=["missing", "negative", "float"])
def test_workloads_need_a_dry_run_prompt_count(tmp_path, value):
    config = yaml.safe_load(DEFAULT_CONFIG.read_text())
    config["workloads"][0]["dry_run_prompts_per_conc"] = value
    if value is None:
        del config["workloads"][0]["dry_run_prompts_per_conc"]
    path = tmp_path / "e2e.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ConfigError, match="dry_run_prompts_per_conc"):
        load_config(path)


def test_dry_run_sends_prompts_no_point_sends_and_no_warmups(tmp_path):
    workload = {**load_config()["workloads"][0], "dry_run_prompts_per_conc": 5, "seed": 0}

    def flags(conc, dry_run):
        argv = client.client_argv("http://x", "m", "/t", workload, conc, tmp_path / "r.json", dry_run=dry_run)
        return {key: argv[argv.index(key) + 1] for key in ("--seed", "--num-prompts", "--num-warmups")}

    assert flags(32, True) == {"--seed": "1000032", "--num-prompts": "160", "--num-warmups": "0"}
    scored = flags(32, False)
    assert scored["--seed"] == "32" and scored["--num-warmups"] == str(workload["warmups_per_conc"] * 32)
    assert scored["--num-prompts"] == str(client.num_prompts(workload, 32))
    seeds = {flags(conc, False)["--seed"] for conc in range(1, 513)}
    assert not seeds & {flags(conc, True)["--seed"] for conc in range(1, 513)}


@pytest.mark.parametrize("concurrency", [None, [1, 1]], ids=["missing", "repeated"])
def test_every_model_needs_a_valid_concurrency(tmp_path, concurrency):
    config = yaml.safe_load(DEFAULT_CONFIG.read_text())
    config["models"]["glm52-fp8"]["concurrency"] = concurrency
    if concurrency is None:
        del config["models"]["glm52-fp8"]["concurrency"]
    path = tmp_path / "e2e.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ConfigError, match="model glm52-fp8 needs concurrency"):
        load_config(path)


def run_pr(tmp_path, comments, out="plan"):
    allowlist = tmp_path / "allowlist.yaml"
    allowlist.write_text("reviewers: [alice, bob]\n")
    path = tmp_path / f"{out}-comments.json"
    path.write_text(json.dumps(comments))
    argv = ["--commit", COMMIT, "--out", str(tmp_path / out), "--run-id", "7", "--force"]
    return plan.main([*argv, "--pr-comments", str(path), "--allowlist", str(allowlist)])


def test_the_latest_reviewer_comment_selects_the_pr_models(tmp_path):
    comments = [
        {"user": "alice", "body": "/e2e-perf-mi355x all"},
        {"user": "BOB", "body": "/e2e-perf-mi355x GLM52-FP8, missing"},
        {"user": "mallory", "body": "/e2e-perf-mi355x glm52-fp4"},
        {"user": "alice", "body": "/agentx-mi355x glm52-fp4"},
    ]
    assert run_pr(tmp_path, comments) == 0
    manifest = read_json(tmp_path / "plan/manifest.json")
    assert [g["model"]["id"] for g in manifest["groups"]] == ["glm52-fp8"]


@pytest.mark.parametrize(
    "comments",
    [
        [],
        [{"user": "mallory", "body": "/e2e-perf-mi355x all"}],
        [{"user": "alice", "body": "/agentx-mi355x all"}],
    ],
    ids=["none", "outsider", "agentx-command"],
)
def test_a_pr_run_needs_an_allowlisted_reviewers_request(tmp_path, capsys, comments):
    assert run_pr(tmp_path, comments) == 1
    assert not (tmp_path / "plan").exists()
    assert "No e2e perf reviewer has authorized this PR" in capsys.readouterr().err


def test_a_request_that_selects_no_model_skips_the_pr_run(tmp_path, monkeypatch):
    output = tmp_path / "github-output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    assert run_pr(tmp_path, [{"user": "alice", "body": "/e2e-perf-mi355x missing"}]) == 0
    assert not (tmp_path / "plan").exists()
    assert "count=0" in output.read_text() and "skipped=true" in output.read_text()


def e2e_workflow():
    return yaml.safe_load(
        (Path(DEFAULT_CONFIG).parents[3] / ".github/workflows/e2e-perf-ci.yaml").read_text()
    )


def test_a_labeled_pr_from_this_repository_starts_the_workflow():
    workflow = e2e_workflow()
    assert workflow[True]["pull_request"] == {
        "branches": ["main"],
        "types": ["opened", "synchronize", "reopened", "labeled"],
    }
    gate = workflow["jobs"]["plan"]["if"]
    assert "github.event.pull_request.head.repo.full_name == github.repository" in gate
    assert gate.count("'ci:e2e-perf-mi355x'") == 2
    # Adding ci:priority-high restarts the run at high.
    priority = "github.event.label.name == 'ci:priority-high')"
    assert priority in " ".join(gate.split())
    assert priority in " ".join(workflow["concurrency"]["group"].split())
    assert "'ci:priority-high') && 'high'" in workflow["env"]["AKLR_GPU_PRIORITY"]
    assert workflow["jobs"]["plan"]["permissions"] == {"contents": "read", "pull-requests": "read"}
    steps = workflow["jobs"]["plan"]["steps"]
    comments = next(
        step for step in steps if step.get("name") == "Read the PR comments that may authorize e2e perf"
    )
    assert "issues/$PR_NUMBER/comments" in comments["run"] and "--paginate" in comments["run"]
    allowlist = next(step for step in steps if step.get("name") == "Read main's allowlist")
    assert allowlist["if"] == "github.event_name != 'schedule'"
    resolve = next(step for step in steps if step.get("id") == "resolve")
    assert '--pr-comments "$RUNNER_TEMP/$PR_COMMENTS"' in resolve["run"]
    assert '--allowlist "$RUNNER_TEMP/$ALLOWLIST"' in resolve["run"]
    publish = workflow["jobs"]["publish"]["if"]
    assert "github.ref == 'refs/heads/main'" in publish and "pull_request" not in publish


def test_a_skipped_schedule_gate_does_not_skip_the_sweep():
    """A PR or manual run skips schedule-gate; without a status function the sweep inherits that skip."""
    sweep = " ".join(e2e_workflow()["jobs"]["sweep"]["if"].split())
    assert "!cancelled() && needs.plan.result == 'success'" in sweep


def test_workflow_queue_allowlist_matches_the_allowlist_file():
    concurrency = e2e_workflow()["concurrency"]
    lists = re.findall(r"fromJSON\('(\[[^']*\])'\),\s*github\.triggering_actor\)", concurrency["group"])
    assert len(lists) == 1
    assert json.loads(lists[0]) == load_reviewers()
    assert "format('e2e-perf-pr-{0}', github.event.pull_request.number)" in concurrency["group"]
    assert "format('e2e-perf-refused-{0}', github.run_id)" in concurrency["group"]
    assert concurrency["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"
