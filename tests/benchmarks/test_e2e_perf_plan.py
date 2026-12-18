# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Plan skips a group only when its run key matches a complete published result."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from e2e_perf import client, launcher, plan
from e2e_perf.model_config import DEFAULT_CONFIG, groups, load_config, load_recipe, recipe_path
from e2e_perf.runtime import switches
from e2e_perf.utils import read_into_page_cache
from utils.files import read_json
from utils.gh import ConfigError
from utils.image import ci_images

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


def test_kimi_k31_pro_is_planned_on_both_stack_images_at_tp8(tmp_path):
    """Kimi-K3.1-Pro serves on stack.json's SGLang and vLLM images with stack.json's AITER, not on the Kimi-K3.1
    image (on SGLang, its recipe's command links the AITER headers where SGLang 1.0.0's JIT builds look for them)."""
    manifest = run_plan(tmp_path, "--models", "kimik31pro-fp4")
    assert sorted(g["framework"]["id"] for g in manifest["groups"]) == ["sglang", "vllm"]
    images = ci_images()
    for group in manifest["groups"]:
        assert group["status"] == "planned" and group["gpus"] == 8
        framework = group["framework"]["id"]
        spec = read_json(
            tmp_path / f"plan/models/kimik31pro-fp4/targets/mi355x/frameworks/{framework}/plan.json"
        )
        assert spec["image"]["run"] == images[framework] and spec["recipe"].get("aiter", "image") == "stack"
        assert spec["weights"] == {"repo": "moonshotai/Kimi-K3.1-Pro"}


def test_kimi_k31_pro_recipes_pin_their_drafts():
    """The offline hub serves a draft at the revision its recipe names; unpinned, it would be the hub's newest."""
    drafts = {}
    for group in groups(load_config(), models="kimik31pro-fp4"):
        command = load_recipe(group)["launch"]["command"]
        if group["framework"]["id"] == "sglang":
            draft = command[command.index("--speculative-draft-model-path") + 1]
            drafts["sglang"] = (draft, command[command.index("--speculative-draft-model-revision") + 1])
        else:
            spec = json.loads(command[command.index("--speculative-config") + 1])
            drafts["vllm"] = (spec["model"], spec["revision"])
            assert spec["rejection_sample_method"] == "synthetic"
    assert drafts == {
        "sglang": ("RadixArk/Kimi-K3.1-Dflash2-Preview", "d0d8bc2e3c6d0a195d2e00a49017e71ca8d881f1"),
        "vllm": ("Inferact/Kimi-K3.1-Pro-DSpark-preview", "6a2ef20a05efe88aabbf9ecaa12d020c3b0edf94"),
    }


@pytest.mark.parametrize(
    ("layout", "first", "second"),
    [
        ("aiter_meta/csrc", "{site}/csrc -> aiter_meta/csrc", "skipped, {site}/csrc exists"),
        ("csrc", "skipped, {site}/csrc exists", "skipped, {site}/csrc exists"),
    ],
    ids=["pip-install", "source-checkout"],
)
def test_kimi_k31_pro_on_sglang_puts_aiters_headers_where_sglang_looks(tmp_path, layout, first, second):
    """The SGLang recipe's bash wrapper links <site-packages>/csrc to a pip-installed AITER's aiter_meta/csrc, where
    SGLang 1.0.0's JIT looks for AITER's headers, leaves a source checkout's csrc as it is, and hands the server its
    arguments unchanged, on every start."""
    (group,) = groups(load_config(), models="kimik31pro-fp4", frameworks="sglang")
    command = load_recipe(group)["launch"]["command"]
    assert command[:2] == ["bash", "-c"] and command[3:7] == ["_", "python3", "-m", "sglang.launch_server"]
    site = tmp_path / "site-packages"
    (site / "aiter").mkdir(parents=True)
    (site / "aiter" / "__init__.py").write_text("")
    if layout == "aiter_meta/csrc":
        (site / "aiter" / "install_mode").write_text("install")
    (site / layout / "include").mkdir(parents=True)
    (site / layout / "include" / "hip_reduce.h").write_text("")
    server_args = command[7:]
    env = {
        **os.environ,
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}",
        "PYTHONPATH": str(site),
    }
    printer = "import json, sys; print(json.dumps(sys.argv[1:]))"
    for expected in (first, second):
        done = subprocess.run(
            [*command[:4], sys.executable, "-c", printer, *server_args],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        link_line, argv_line = done.stdout.splitlines()
        assert link_line == f"aiter headers link: {expected.format(site=site.resolve())}"
        assert json.loads(argv_line) == server_args
    assert (site / "csrc" / "include" / "hip_reduce.h").is_file()
    assert (site / "csrc").is_symlink() == (layout == "aiter_meta/csrc")


def test_kimi_k31_pro_on_vllm_keeps_the_default_indexer_cache():
    """vLLM 0.35.0 on ROCm takes an MXFP4 indexer cache for DeepSeek-V4 and V4.1 only: InferenceX's
    indexer_kv_dtype mxfp4 stops Kimi-K3.1-Pro's server before it is ready."""
    (group,) = groups(load_config(), models="kimik31pro-fp4", frameworks="vllm")
    command = load_recipe(group)["launch"]["command"]
    configs = [
        json.loads(command[i + 1]) for i, arg in enumerate(command[:-1]) if arg == "--attention-config"
    ]
    assert all("indexer_kv_dtype" not in config for config in configs)


def test_muse_spark_on_vllm_is_planned_on_the_stacks_aiter(tmp_path):
    """On vLLM, Muse's BF16 projections reach AKLR's kernels through aiter's provider, which the image's
    AITER lacks."""
    run_plan(tmp_path, "--models", "musespark-fp4", "--frameworks", "vllm")
    spec = read_json(tmp_path / "plan/models/musespark-fp4/targets/mi355x/frameworks/vllm/plan.json")
    assert spec["recipe"]["aiter"] == "stack"


def test_muse_spark_is_planned_on_sglang_at_tp8_and_ep8_on_the_images_aiter(tmp_path):
    """Muse Spark on SGLang serves on stack.json's SGLang image with the image's own AITER and FlyDSL, the
    ones SGLang 1.0.0's Muse Spark kernels ship with."""
    manifest = run_plan(tmp_path, "--models", "musespark-fp4", "--frameworks", "sglang")
    (group,) = manifest["groups"]
    assert group["status"] == "planned" and group["gpus"] == 8
    spec = read_json(tmp_path / "plan/models/musespark-fp4/targets/mi355x/frameworks/sglang/plan.json")
    assert spec["image"]["run"] == ci_images()["sglang"] and spec["recipe"].get("aiter", "image") == "image"
    assert spec["weights"] == {"repo": "amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4"}
    command = spec["recipe"]["launch"]["command"]
    assert command[command.index("--tp-size") + 1] == "8" and command[command.index("--ep-size") + 1] == "8"


def test_muse_spark_on_sglang_pins_its_draft():
    """The offline hub serves the DFlash2 draft at the revision the recipe names; unpinned, it would be the
    hub's newest."""
    (group,) = groups(load_config(), models="musespark-fp4", frameworks="sglang")
    command = load_recipe(group)["launch"]["command"]
    assert command[command.index("--speculative-draft-model-path") + 1] == "RadixArk/Muse-Spark-Open-DFlash2"
    revision = command[command.index("--speculative-draft-model-revision") + 1]
    assert revision == "46c90f412549c472941a68382d91a99e5e6372a0"


def test_muse_spark_on_sglang_serves_every_concurrency_on_sglangs_own_forward():
    """One server serves every concurrency on SGLang's own forward, so the recipe leaves out the monokernel
    flag of the cookbook's low-concurrency command."""
    (group,) = groups(load_config(), models="musespark-fp4", frameworks="sglang")
    assert "--enable-amd-monokernel" not in load_recipe(group)["launch"]["command"]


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
        (Path(DEFAULT_CONFIG).parents[2] / ".github/workflows/e2e-perf-ci.yaml").read_text()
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


def test_a_labeled_pr_from_this_repository_starts_the_workflow():
    workflow = e2e_workflow()
    assert workflow[True]["pull_request"] == {
        "branches": ["main"],
        "types": ["opened", "synchronize", "reopened", "labeled"],
    }
    job = workflow["jobs"]["e2e-perf"]
    gate = job["if"]
    assert "github.event.pull_request.head.repo.full_name == github.repository" in gate
    assert gate.count("'ci:e2e-perf-mi355x'") == 2
    assert "vars.AKLR_E2E_PERF_SCHEDULE_ENABLED == 'true'" in gate
    assert job["uses"] == "./.github/workflows/reusable-gpu-sweep.yaml" and "secrets" not in job
    assert job["with"]["package"] == "e2e_perf"
    assert (job["with"]["max-parallel"], job["with"]["sweep-minutes"]) == (4, 960)
    shared = sweep_workflow()
    # The scale sets have no priority: ci:priority-high neither starts nor restarts the run.
    assert "ci:priority-high" not in gate and "ci:priority-high" not in workflow["concurrency"]["group"]
    assert "AKLR_GPU_PRIORITY" not in str(workflow) + str(shared)
    assert job["permissions"] == {"actions": "read", "contents": "read", "pull-requests": "read"}
    assert shared["jobs"]["plan"]["permissions"] == {"contents": "read", "pull-requests": "read"}
    steps = shared["jobs"]["plan"]["steps"]
    comments = next(
        step for step in steps if step.get("name") == "Read the PR comments that may authorize the run"
    )
    assert comments["if"] == "github.event_name == 'pull_request'"
    assert "issues/$PR_NUMBER/comments" in comments["run"] and "--paginate" in comments["run"]
    allowlist = next(step for step in steps if step.get("name") == "Read main's allowlist")
    assert allowlist["if"] == "github.event_name != 'schedule'"
    resolve = next(step for step in steps if step.get("id") == "resolve")
    assert '--pr-comments "$RUNNER_TEMP/$PR_COMMENTS"' in resolve["run"]
    assert '--allowlist "$RUNNER_TEMP/$ALLOWLIST"' in resolve["run"]
    publish = shared["jobs"]["publish"]["if"]
    assert "github.ref == 'refs/heads/main'" in publish and "pull_request" not in publish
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


def test_a_skipped_schedule_gate_does_not_skip_the_sweep():
    """A PR or manual run skips schedule-gate; without a status function the sweep inherits that skip."""
    sweep = " ".join(sweep_workflow()["jobs"]["sweep"]["if"].split())
    assert "!cancelled() && needs.plan.result == 'success'" in sweep


def test_workflow_queue_leaves_the_allowlist_to_the_plan_job():
    concurrency = e2e_workflow()["concurrency"]
    assert "triggering_actor" not in concurrency["group"] and "fromJSON" not in concurrency["group"]
    assert "github.ref != 'refs/heads/main'" in concurrency["group"]
    assert "format('e2e-perf-pr-{0}', github.event.pull_request.number)" in concurrency["group"]
    assert "format('e2e-perf-branch-{0}', github.run_id)" in concurrency["group"]
    assert concurrency["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"
