# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Plan: a group is skipped only when its run key matches a complete published result. Also what every
benchmark's plan shares: the targets (targets.yaml), their images (stack.json) and the InferenceX client pin."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from accuracy import model_config as accuracy_config
from e2e_perf import client, launcher, plan
from e2e_perf import model_config as e2e_config
from e2e_perf.model_config import DEFAULT_CONFIG, groups, load_config, load_recipe, recipe_path
from e2e_perf.runtime import switches
from e2e_perf.utils import read_into_page_cache
from mono import serving_config as sc
from utils import image as ci_image
from utils import inferencex, targets
from utils.files import read_json
from utils.gh import ConfigError
from utils.image import ci_images
from utils.launcher import container_command
from utils.targets import load_targets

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
    assert {"glm53-fp4", "glm53-fp8", "musespark-fp4"} <= groups.keys()
    assert all(g["status"] == "planned" for g in manifest["groups"])
    spec = read_json(tmp_path / "plan/models/glm53-fp8/targets/mi355x/frameworks/sglang/plan.json")
    assert spec["model"]["id"] == "glm53-fp8" and spec["image"]["run"].split("@")[1].startswith("sha256:")
    assert spec["aklr_sha"] == COMMIT and spec["run_key"] == groups["glm53-fp8"]["run_key"]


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
    latest["groups"]["glm53-fp8/mi355x/sglang"]["run_key"] = "stale"
    again = run_plan(tmp_path, latest=latest, out="again")
    for group in again["groups"]:
        assert group["status"] == ("planned" if group["model"]["id"] == "glm53-fp8" else "skipped")


@pytest.mark.parametrize(
    "change",
    [
        {"aklr_sha": "d" * 40},
        {"gpu_runner": "aklr-gpu-mi300x"},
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
        "gpu_runner": "aklr-gpu-mi355x",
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
        if group["model"]["id"] == "glm53-fp8":
            raise FileNotFoundError("no recipe")
        return real(group)

    monkeypatch.setattr(plan, "load_recipe", load)
    manifest = run_plan(tmp_path)
    failed = [g for g in manifest["groups"] if g["status"] != "planned"]
    assert [(g["model"]["id"], g["status"]) for g in failed] == [("glm53-fp8", "resolve-failed")]
    assert "no recipe" in failed[0]["error"]


def test_kimi_k3_is_planned_on_the_stacks_aiter(tmp_path):
    """The recipe names the AITER its two modes serve on; the CI sweep job passes it to install_aklr.sh itself, and
    the local Docker launcher's container does the same."""
    run_plan(tmp_path)
    for framework in ("vllm", "sglang"):
        spec = read_json(tmp_path / f"plan/models/kimik3-fp4/targets/mi355x/frameworks/{framework}/plan.json")
        assert spec["recipe"]["aiter"] == "stack"
    script = container_command(launcher.SECTION)
    assert 'scripts/install_aklr.sh /e2e/cache "$E2E_FRAMEWORK" "$E2E_AITER"' in script
    glm = read_json(tmp_path / "plan/models/glm53-fp8/targets/mi355x/frameworks/sglang/plan.json")
    assert "aiter" not in glm["recipe"]  # the image's own


def test_kimi_k31_pro_is_planned_on_both_stack_images_at_tp8(tmp_path):
    """Kimi-K3.1-Pro serves on stack.json's SGLang and vLLM images with stack.json's AITER, not on the Kimi-K3.1
    image (on SGLang, its recipe's command links the AITER headers where SGLang 1.0.0's JIT builds look for them)."""
    manifest = run_plan(tmp_path, "--models", "kimik31pro-fp4")
    assert sorted(g["framework"]["id"] for g in manifest["groups"]) == ["sglang", "vllm"]
    images = ci_images("gfx950")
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
    assert (
        spec["image"]["run"] == ci_images("gfx950")["sglang"]
        and spec["recipe"].get("aiter", "image") == "image"
    )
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
        "AKLR_PLUGIN": "1",
        "AKLR_PLUGIN_VLLM": "1",
        "AKLR_PLUGIN_AITER": "1",
    }
    assert switches("sglang", "disabled") == {
        "AKLR_PLUGIN": "0",
        "AKLR_PLUGIN_SGLANG": "0",
        "AKLR_PLUGIN_AITER": "0",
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
    config["models"]["glm53-fp8"]["concurrency"] = concurrency
    if concurrency is None:
        del config["models"]["glm53-fp8"]["concurrency"]
    path = tmp_path / "e2e.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ConfigError, match="model glm53-fp8 needs concurrency"):
        load_config(path)


def run_pr(tmp_path, comments, out="plan", labels=("ci:e2e-perf", "ci:mi355x")):
    allowlist = tmp_path / "allowlist.yaml"
    allowlist.write_text("reviewers: [alice, bob]\n")
    path = tmp_path / f"{out}-comments.json"
    path.write_text(json.dumps(comments))
    label_path = tmp_path / f"{out}-labels.json"
    label_path.write_text(json.dumps(list(labels)))
    argv = ["--commit", COMMIT, "--out", str(tmp_path / out), "--run-id", "7", "--force"]
    return plan.main(
        [*argv, "--pr-comments", str(path), "--pr-labels", str(label_path), "--allowlist", str(allowlist)]
    )


def test_the_latest_reviewer_comment_selects_the_pr_models(tmp_path):
    comments = [
        {"user": "alice", "body": "/e2e-perf all"},
        {"user": "BOB", "body": "/e2e-perf GLM53-FP8, missing"},
        {"user": "mallory", "body": "/e2e-perf glm53-fp4"},
        {"user": "alice", "body": "/mono glm53-fp4"},
    ]
    assert run_pr(tmp_path, comments) == 0
    manifest = read_json(tmp_path / "plan/manifest.json")
    assert [g["model"]["id"] for g in manifest["groups"]] == ["glm53-fp8"]


@pytest.mark.parametrize(
    "comments",
    [
        [],
        [{"user": "mallory", "body": "/e2e-perf all"}],
        [{"user": "alice", "body": "/mono all"}],
    ],
    ids=["none", "outsider", "mono-command"],
)
def test_a_pr_run_needs_an_allowlisted_reviewers_request(tmp_path, capsys, comments):
    assert run_pr(tmp_path, comments) == 1
    assert not (tmp_path / "plan").exists()
    assert "No e2e perf reviewer has authorized this PR" in capsys.readouterr().err


def test_a_request_that_selects_no_model_skips_the_pr_run(tmp_path, monkeypatch):
    output = tmp_path / "github-output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    assert run_pr(tmp_path, [{"user": "alice", "body": "/e2e-perf missing"}]) == 0
    assert not (tmp_path / "plan").exists()
    assert "count=0" in output.read_text() and "skipped=true" in output.read_text()


def test_a_pr_runs_on_the_machines_its_labels_name_and_skips_without_one(tmp_path, monkeypatch, capsys):
    output = tmp_path / "github-output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    request = [{"user": "alice", "body": "/e2e-perf glm53-fp4"}]
    # no machine label: nothing to run on
    assert run_pr(tmp_path, request, out="none", labels=["ci:e2e-perf", "ci:eval"]) == 0
    assert not (tmp_path / "none").exists() and "skipped=true" in output.read_text()
    assert "add one or more of `ci:mi355x`, `ci:mi300x`" in capsys.readouterr().out.lower()
    # MI300X alone: the model has no recipe there
    assert run_pr(tmp_path, request, out="mi300x", labels=["ci:e2e-perf", "CI:MI300X"]) == 1
    assert "no group selected on mi300x" in capsys.readouterr().err
    assert run_pr(tmp_path, request, out="both", labels=["ci:mi300x", "ci:e2e-perf", "ci:mi355x"]) == 0
    groups = read_json(tmp_path / "both/manifest.json")["groups"]
    assert [(g["model"]["id"], g["target"]["id"]) for g in groups] == [("glm53-fp4", "mi355x")]


def test_a_manual_run_measures_the_targets_it_names(tmp_path):
    argv = ["--commit", COMMIT, "--run-id", "7", "--force"]
    assert plan.main([*argv, "--targets", "mi300x", "--out", str(tmp_path / "a")]) == 1
    assert (
        plan.main([*argv, "--targets", "mi355x", "--models", "glm53-fp8", "--out", str(tmp_path / "b")]) == 0
    )
    assert [g["target"]["id"] for g in read_json(tmp_path / "b/manifest.json")["groups"]] == ["mi355x"]
    assert plan.main([*argv, "--targets", "mi999x", "--out", str(tmp_path / "c")]) == 1


WORKFLOWS = Path(DEFAULT_CONFIG).parents[2] / ".github/workflows"
ACTIONS = WORKFLOWS.parent / "actions"
CALLERS = {"e2e-perf-ci.yaml": "e2e", "mono-ci.yaml": "mono", "accuracy-ci.yaml": "accuracy"}


def load_workflow(name):
    return yaml.safe_load((WORKFLOWS / name).read_text())


def e2e_workflow():
    return load_workflow("e2e-perf-ci.yaml")


def action(name):
    return yaml.safe_load((ACTIONS / name / "action.yaml").read_text())


@pytest.mark.parametrize(("name", "job"), CALLERS.items())
def test_each_benchmark_calls_the_shared_workflow_for_its_labeled_prs_and_schedule(name, job):
    workflow = load_workflow(name)
    assert workflow[True]["pull_request"] == {
        "branches": ["main", "refactor/main"],
        "types": ["opened", "synchronize", "reopened", "labeled"],
    }
    call = workflow["jobs"][job]
    assert call["uses"] == "./.github/workflows/benchmark.yaml"
    # A called workflow's jobs get no more than its caller's: schedule-gate's and plan's together.
    assert call["permissions"] == {"actions": "read", "contents": "read", "pull-requests": "read"}
    args = call["with"]
    assert args["label"] == f"ci:{name.removesuffix('-ci.yaml')}"
    assert args["targets"] == "${{ inputs.targets }}"
    assert workflow[True]["workflow_dispatch"]["inputs"]["targets"]["default"] == "all"
    group = workflow["concurrency"]["group"]
    # the benchmark's label, or a machine label beside it, starts a run
    assert f"'{args['label']}'" in group and "startsWith(github.event.label.name, 'ci:mi')" in group
    prefix = f"AKLR_{job.upper().replace('E2E', 'E2E_PERF')}"
    assert args["schedule_enabled"] == f"${{{{ vars.{prefix}_SCHEDULE_ENABLED == 'true' }}}}"
    assert args["schedule_cron"] == f"${{{{ vars.{prefix}_SCHEDULE_CRON }}}}"
    # The hourly tick is at the default cron's minute, which schedule-due takes as the tick's.
    [tick] = workflow[True]["schedule"]
    assert tick["cron"] == args["schedule_default"].split()[0] + " * * * *"
    assert set(args) <= set(load_workflow("benchmark.yaml")[True]["workflow_call"]["inputs"])


def test_a_labeled_pr_from_this_repository_starts_the_plan_and_never_publishes():
    jobs = load_workflow("benchmark.yaml")["jobs"]
    gate = jobs["plan"]["if"]
    assert "github.event.pull_request.head.repo.full_name == github.repository" in gate
    assert gate.count("inputs.label") == 2
    assert "startsWith(github.event.label.name, 'ci:mi')" in gate
    # every target's machine label starts it
    assert all(targets.machine_label(target_id).startswith("ci:mi") for target_id in targets.load_targets())
    assert "needs.schedule-gate.outputs.due == 'true'" in gate
    assert jobs["plan"]["permissions"] == {"contents": "read", "pull-requests": "read"}
    steps = jobs["plan"]["steps"]
    assert {"uses": "./.github/actions/read-authorization"} in steps
    read = {step["name"]: step for step in action("read-authorization")["runs"]["steps"]}
    comments = read["Read the PR comments that may authorize the run"]
    assert "issues/$PR_NUMBER/comments" in comments["run"] and "--paginate" in comments["run"]
    labels = read["Read the PR labels that choose the machines"]
    assert "issues/$PR_NUMBER/labels" in labels["run"] and "pr-labels.json" in labels["run"]
    assert read["Read main's allowlist"]["if"] == "github.event_name != 'schedule'"
    assert "contents/benchmarks/allowlist.yaml?ref=main" in read["Read main's allowlist"]["run"]
    resolve = next(step for step in steps if step.get("id") == "resolve")
    assert '--pr-comments "$RUNNER_TEMP/$PR_COMMENTS" --pr-labels "$RUNNER_TEMP/$PR_LABELS"' in resolve["run"]
    assert '--targets "$TARGETS"' in resolve["run"]
    assert '--allowlist "$RUNNER_TEMP/$ALLOWLIST"' in resolve["run"]
    publish = jobs["publish"]["if"]
    assert "github.ref == 'refs/heads/main'" in publish and "pull_request" not in publish


def test_a_skipped_schedule_gate_does_not_skip_the_sweep():
    """A PR or manual run skips schedule-gate; without a status function the sweep inherits that skip."""
    sweep = " ".join(load_workflow("benchmark.yaml")["jobs"]["sweep"]["if"].split())
    assert "!cancelled() && needs.plan.result == 'success'" in sweep


def test_workflow_queue_leaves_the_allowlist_to_the_plan_job():
    concurrency = e2e_workflow()["concurrency"]
    assert "triggering_actor" not in concurrency["group"] and "fromJSON" not in concurrency["group"]
    assert "github.ref != 'refs/heads/main'" in concurrency["group"]
    assert "format('e2e-perf-pr-{0}', github.event.pull_request.number)" in concurrency["group"]
    assert "format('e2e-perf-refused-{0}', github.run_id)" in concurrency["group"]
    assert concurrency["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"


MI30X = "example.invalid/sglang:mi30x@sha256:" + "a" * 64
MI35X = "example.invalid/sglang:mi35x@sha256:" + "b" * 64
VLLM = "example.invalid/vllm:any@sha256:" + "c" * 64


@pytest.fixture
def stack(tmp_path, monkeypatch):
    path = tmp_path / "stack.json"
    path.write_text(json.dumps({"sglang_image": {"gfx942": MI30X, "gfx950": MI35X}, "vllm_image": VLLM}))
    monkeypatch.setattr(ci_image, "STACK", path)
    return path


def test_an_image_pinned_per_arch_is_taken_for_the_arch_and_one_image_for_every_arch(stack):
    assert ci_image.ci_images("gfx942", stack) == {"sglang": MI30X, "vllm": VLLM}
    assert ci_image.ci_images("gfx950", stack) == {"sglang": MI35X, "vllm": VLLM}
    assert ci_image.run_image("sglang", "gfx942") == MI30X
    assert ci_image.run_image("vllm", "gfx942") == VLLM


def test_an_arch_without_an_image_is_an_error_of_its_framework_only(stack):
    with pytest.raises(ValueError, match="sglang_image pins no image for gfx90a"):
        ci_image.run_image("sglang", "gfx90a")
    assert ci_image.run_image("vllm", "gfx90a") == VLLM


def test_an_image_not_pinned_by_digest_is_an_error(stack):
    stack.write_text(
        json.dumps({"sglang_image": {"gfx950": "example.invalid/sglang:latest"}, "vllm_image": VLLM})
    )
    with pytest.raises(ValueError, match="sglang_image must be an image tag pinned by digest"):
        ci_image.run_image("sglang", "gfx950")


def test_stack_json_pins_each_framework_for_every_target_arch():
    for target in load_targets().values():
        images = ci_image.ci_images(target["arch"])
        assert all(ci_image.pinned_image(image) for image in images.values())


# targets.yaml: the machines the benchmarks measure on, each a Machine of AKLR of its arch, with its runner.
MI355X = {
    "machine": "MI355X",
    "arch": "gfx950",
    "gpu_name_pattern": r"\bMI355X\b",
    "gpu_count": 8,
    "runner": "aklr-gpu-mi355x",
}


def load(tmp_path: Path, **entries) -> dict:
    path = tmp_path / "targets.yaml"
    path.write_text(yaml.safe_dump({"targets": entries}))
    return targets.load_targets.__wrapped__(path)


def test_the_machines_are_known_to_aklr_with_their_arch():
    machines = targets.known_machines()
    assert (machines["MI355X"], machines["MI300X"]) == ("gfx950", "gfx942")


def test_each_machine_has_its_runner_and_gpus():
    assert targets.load_targets()["mi355x"] == MI355X
    assert targets.runner("mi300x") == "aklr-gpu-mi300x"
    assert targets.hardware("mi300x") == {
        "gpu_name_pattern": r"\bMI300X\b",
        "gpu_arch": "gfx942",
        "gpu_count": 8,
    }


@pytest.mark.parametrize(
    ("target_id", "change", "message"),
    [
        ("mi355", {}, "a Machine's name in lower case"),
        ("mi355x", {"machine": "MI999X"}, "a Machine's name in lower case"),
        ("mi355x", {"arch": "gfx942"}, "MI355X is of gfx950"),
        ("mi355x", {"gpu_count": 0}, "gpu_count must be a positive integer"),
        ("mi355x", {"runner": " "}, "runner must be a nonempty string"),
        ("mi355x", {"gpu_name_pattern": "("}, "invalid gpu_name_pattern"),
        ("mi355x", {"label": "x"}, "needs exactly"),
    ],
)
def test_a_target_off_the_rules_is_refused(tmp_path, target_id, change, message):
    with pytest.raises(ConfigError, match=message):
        load(tmp_path, **{target_id: {**MI355X, **change}})


def test_an_unknown_target_is_refused():
    with pytest.raises(ConfigError, match="unknown target 'mi999x'"):
        targets.runner("mi999x")


def test_each_group_runs_on_its_targets_machine_in_a_container_of_its_planned_image():
    workflow = load_workflow("benchmark.yaml")
    sweep = workflow["jobs"]["sweep"]
    assert sweep["runs-on"] == "${{ matrix.runner }}"
    assert sweep["container"]["image"] == "${{ matrix.image }}"
    assert "--device=/dev/kfd --device=/dev/dri" in sweep["container"]["options"]
    assert [volume.rsplit(":", 2)[1:] for volume in sweep["container"]["volumes"]] == [
        ["/mnt/hf_cache", "ro"]
    ]
    assert "vars.AKLR_HF_CACHE_MI300X" in sweep["container"]["volumes"][0]
    check = sweep["steps"][0]
    assert check["if"] == "matrix.target == 'mi300x' && vars.AKLR_HF_CACHE_MI300X == ''"
    assert "exit 1" in check["run"]
    text = yaml.safe_dump(workflow)
    assert "gpu_job.sh" not in text and "SAFE_" not in text and "gpu_priority" not in text


# One InferenceX client pin, benchmarks/inferencex.yaml, for every benchmark: none keeps its own.
def test_every_benchmark_runs_the_pinned_client():
    pin = inferencex.client()
    assert e2e_config.load_config()["client"] == pin
    assert accuracy_config.load_config()["client"]["inferencex"] == pin
    # mono's plan copies the template's client into every run
    assert sc.template()["client"] == pin


def own_pin(path, config, edit):
    data = yaml.safe_load(config.read_text())
    edit(data)
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.mark.parametrize("benchmark", ["e2e_perf", "accuracy", "mono"])
def test_a_pin_of_its_own_is_refused(tmp_path, benchmark):
    pin = inferencex.client()
    if benchmark == "e2e_perf":
        with pytest.raises(ConfigError, match="remove client"):
            e2e_config.load_config(
                own_pin(tmp_path / "e2e.yaml", e2e_config.DEFAULT_CONFIG, lambda c: c.update(client=pin))
            )
    elif benchmark == "accuracy":
        path = own_pin(
            tmp_path / "accuracy.yaml",
            accuracy_config.DEFAULT_CONFIG,
            lambda c: c["client"].update(inferencex=pin),
        )
        with pytest.raises(ConfigError, match="client.inferencex"):
            accuracy_config.load_config(path)
    else:
        schema = json.loads(sc.RECIPE_SCHEMA.read_text())
        schema["$defs"]["client"] = {"const": pin}
        path = tmp_path / "serving.schema.json"
        path.write_text(json.dumps(schema))
        with pytest.raises(sc.RecipeError, match="must not pin a client"):
            sc.template(path)
