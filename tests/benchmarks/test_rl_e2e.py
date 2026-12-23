# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The RL CI where it meets this repository, on a CPU: the package's command line, the planner's pinned image,
manual-run authorization and long-run overrides, the section of the site a run publishes into, triage's reading of
the repository's own paths, the SaFE job's resources, what a pod's script does before its run, and the contracts
between the workflows and the code they call. tests/benchmarks/rl_e2e/ holds the bench's own tests."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import yaml
from rl_e2e import __main__ as cli
from rl_e2e import plan as planner
from rl_e2e import report, triage

REPO = Path(__file__).resolve().parents[2]
BENCH = REPO / "benchmarks" / "rl_e2e"
WORKFLOWS = REPO / ".github" / "workflows"
RECIPE = BENCH / "recipes" / "rl_e2e.yaml"
POD_SETUP = BENCH / "runners" / "pod_setup.sh"
SHA = "c" * 40
AITER = "a" * 40
RL_WORKFLOWS = ("rl-daily-ci.yaml", "rl-convergence-ci.yaml")


def script(name: str) -> ModuleType:
    """A script of .github/scripts, which is no package."""
    spec = importlib.util.spec_from_file_location(name, REPO / ".github" / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text())


def triggers(loaded: dict) -> dict:
    """A workflow's `on`: YAML 1.1 reads the bare key as the boolean."""
    return loaded[True]


def steps(loaded: dict):
    for job_id, job in loaded["jobs"].items():
        for step in job.get("steps") or ():
            if isinstance(step, dict):
                yield job_id, job, step


def plan_args(out: Path, *more: str) -> list[str]:
    return ["--commit", SHA, "--aiter-mode", "stack", "--aiter-sha", AITER, "--out", str(out), *more]


# ------------------------------------------------------------------ the package's command line


def test_the_package_dispatches_its_commands_and_refuses_another(capsys):
    assert cli.main([]) == 2 and cli.main(["no-such-command"]) == 2
    assert "plan" in capsys.readouterr().err
    for module, _takes_arguments in cli.COMMANDS.values():
        assert callable(importlib.import_module(module).main), module


def test_a_command_whose_module_reads_the_command_line_itself_gets_its_arguments(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pytest"])
    with pytest.raises(SystemExit) as stopped:
        cli.main(["bench-contract", "--help"])
    assert stopped.value.code == 0


@pytest.mark.parametrize(
    "path",
    [
        "run_track_b.py",
        "report.py",
        "gates/run_pr_rl_gates.py",
        "gates/verify_bench_contract.py",
        "gates/g3_verdict.py",
        "runners/rollout_sweep_abba.py",
        "runners/kineto_window.py",
    ],
)
def test_a_module_started_by_its_path_finds_the_package(path, tmp_path):
    """A pod starts the bench's modules by path, in an image where benchmarks/ is on no sys.path."""
    done = subprocess.run(
        [sys.executable, str(BENCH / path), "--help"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
    )
    assert done.returncode == 0, done.stderr[-2000:]


# ------------------------------------------------------------------ the planner


def test_the_miles_image_is_pinned_in_the_recipe_and_its_digest_is_the_run_keys(tmp_path):
    image = yaml.safe_load(RECIPE.read_text())["image"]
    assert re.fullmatch(r"[A-Za-z0-9._/:-]+@sha256:[0-9a-f]{64}", image)
    assert planner.main(plan_args(tmp_path / "plan")) == 0
    (plan_file,) = (tmp_path / "plan").glob("qwen35-35b-a3b/**/plan.json")
    made = json.loads(plan_file.read_text())
    assert made["image"] == {"run": image, "digest": image.rsplit("@", 1)[1]}
    assert made["run_key_parts"]["miles_image_digest"] == image.rsplit("@", 1)[1]
    # a digest the caller states stands in the key, and no image is named for a workload to pull
    assert planner.main(plan_args(tmp_path / "stated", "--image-digest", "sha256:" + "1" * 64)) == 0
    (stated,) = (tmp_path / "stated").glob("qwen35-35b-a3b/**/plan.json")
    assert json.loads(stated.read_text())["image"] == {"run": None, "digest": "sha256:" + "1" * 64}


@pytest.mark.parametrize("image", [None, "rocm/sgl-dev:miles", "rocm/sgl-dev:miles@sha256:short"])
def test_a_recipe_whose_image_is_not_pinned_by_digest_plans_nothing(tmp_path, image, capsys):
    config = yaml.safe_load(RECIPE.read_text())
    config["image"] = image
    (tmp_path / "rl_e2e.yaml").write_text(yaml.safe_dump(config))
    assert planner.main(plan_args(tmp_path / "plan", "--config", str(tmp_path / "rl_e2e.yaml"))) == 1
    assert "pinned by digest" in capsys.readouterr().err


def test_a_manual_run_needs_an_allowlisted_reviewer_and_main(tmp_path, capsys):
    allowlist = tmp_path / "allowlist.yaml"
    allowlist.write_text("reviewers:\n  - some-reviewer\n")
    manual = ["--allowlist", str(allowlist), "--manual-ref", "refs/heads/main"]
    assert planner.main(plan_args(tmp_path / "ok", *manual, "--manual-actor", "Some-Reviewer")) == 0
    assert planner.main(plan_args(tmp_path / "stranger", *manual, "--manual-actor", "someone-else")) == 1
    assert "may not start RL end-to-end manually" in capsys.readouterr().out
    off_main = [
        "--allowlist",
        str(allowlist),
        "--manual-ref",
        "refs/heads/topic",
        "--manual-actor",
        "some-reviewer",
    ]
    assert planner.main(plan_args(tmp_path / "branch", *off_main)) == 1
    assert not (tmp_path / "stranger").exists() and not (tmp_path / "branch").exists()


def test_a_long_run_at_another_length_or_eval_set_has_its_own_config_and_key(tmp_path):
    long_run = ["--track", "convergence", "--arm", "off", "--seed", "1234"]
    assert planner.main(plan_args(tmp_path / "recipe", *long_run)) == 0
    assert not (tmp_path / "recipe" / "rl_e2e.yaml").exists()
    asked = [*long_run, "--steps", "100", "--eval-set", "fixed_eval_math500_v2"]
    assert planner.main(plan_args(tmp_path / "asked", *asked)) == 0
    derived = yaml.safe_load((tmp_path / "asked" / "rl_e2e.yaml").read_text())
    section = derived["models"]["qwen35-35b-a3b"]["convergence"]
    assert (
        section["steps"] == 100 and section["eval"]["sets"] == "recipes/eval_sets/fixed_eval_math500_v2.json"
    )
    # the rest of the recipe is as committed, and the committed recipe is not touched
    committed = yaml.safe_load(RECIPE.read_text())
    assert derived["models"]["qwen35-35b-a3b"]["track_b"] == committed["models"]["qwen35-35b-a3b"]["track_b"]
    assert committed["models"]["qwen35-35b-a3b"]["convergence"]["steps"] == 50
    keys = {
        name: json.loads(next((tmp_path / name).glob("qwen35-35b-a3b/**/plan.json")).read_text())
        for name in ("recipe", "asked")
    }
    assert keys["recipe"]["run_key"] != keys["asked"]["run_key"]
    manifest = json.loads((RECIPE.parent / "eval_sets" / "fixed_eval_math500_v2.json").read_text())
    assert keys["asked"]["recipe"]["eval_sets_sha256"] == manifest["sha256"]
    assert json.loads((tmp_path / "asked" / "manifest.json").read_text())["config"] == "rl_e2e.yaml"


@pytest.mark.parametrize(
    ("flags", "said"),
    [
        (["--track", "track_b", "--steps", "3"], "a long run's"),
        (["--track", "convergence", "--eval-set", "no_such_set"], "not a manifest of recipes/eval_sets"),
        (["--track", "convergence", "--eval-set", "../rl_e2e"], "not a manifest of recipes/eval_sets"),
        (["--track", "convergence", "--steps", "0"], "at least one step"),
    ],
)
def test_an_override_that_is_not_a_long_runs_is_refused(tmp_path, capsys, flags, said):
    assert planner.main(plan_args(tmp_path / "plan", *flags)) == 1
    assert said in capsys.readouterr().err and not (tmp_path / "plan").exists()


# ------------------------------------------------------------------ the section of the site


def test_a_groups_verdict_is_one_of_the_home_pages_statuses():
    labels = set(script("build_site").STATUS_LABELS)
    assert set(report.SITE_STATUS.values()) <= labels
    assert {
        "PASS",
        "FAIL",
        "INCOMPLETE",
        "INVALID_NO_TARGET_SERVED",
        "BASELINE_CALIBRATING",
        "NEEDS_RECHECK",
    } == set(report.SITE_STATUS)


def test_the_section_holds_the_page_and_its_entry_on_the_home_page(tmp_path):
    section = tmp_path / "rl"
    (section / "rl_e2e").mkdir(parents=True)
    latest = {
        "schema": "rl_e2e/latest/1",
        "updated": "2026-12-23T01:02:03Z",
        "groups": {
            "qwen35-35b-a3b/mi355x-8gpu/track_b": {"verdict": "FAIL"},
            "qwen35-35b-a3b/mi355x-8gpu/convergence/off": {"verdict": "BASELINE_CALIBRATING"},
            "qwen35-35b-a3b/mi355x-8gpu/convergence/on": {"verdict": "something new"},
        },
    }
    (section / "rl_e2e" / "latest.json").write_text(json.dumps(latest))
    run = {"run_id": "42", "run_url": "https://github.com/AMD-AGI/AKLR/actions/runs/42", "commit": SHA}
    summary = report.write_section(section, run)
    assert summary == json.loads((section / "section.json").read_text())
    assert (summary["schema"], summary["id"], summary["path"], summary["targets"]) == (
        1,
        "rl",
        "index.html",
        3,
    )
    # a verdict the mapping does not know is counted as a failure, never as a pass
    assert summary["status_counts"] == {"failed": 2, "informational": 1}
    assert summary["updated_at"] == "2026-12-23T01:02:03Z" and summary["last_run"] == run
    assert (section / "index.html").read_text() == (BENCH / "site" / "index.html").read_text()
    # a re-render publishes no run: the one on record stays
    assert report.write_section(section)["last_run"] == run


def test_rerendering_a_section_no_run_has_published_to_makes_no_section(tmp_path, capsys):
    section = tmp_path / "rl"
    section.mkdir()
    assert report.main(["manifest", str(section)]) == 0
    assert "nothing to re-render" in capsys.readouterr().out and list(section.iterdir()) == []


def test_the_site_builds_with_the_rl_section_and_can_hide_it(tmp_path):
    data = tmp_path / "site-data"
    (data / "rl" / "rl_e2e").mkdir(parents=True)
    (data / "rl" / "rl_e2e" / "latest.json").write_text(
        json.dumps({"schema": "rl_e2e/latest/1", "groups": {"m/t/track_b": {"verdict": "PASS"}}})
    )
    assert (
        report.main(
            ["manifest", "--run-url", "https://github.com/AMD-AGI/AKLR/actions/runs/7", str(data / "rl")]
        )
        == 0
    )
    assert json.loads((data / "rl" / "manifest.json").read_text())["track_b"]["groups"] == {
        "m/t/track_b": {"verdict": "PASS"}
    }
    build_site = script("build_site")
    assert build_site.main(["--data", str(data), "--out", str(tmp_path / "site"), "--commit", SHA]) == 0
    home = (tmp_path / "site" / "index.html").read_text()
    assert 'href="rl/index.html"' in home and "RL end-to-end (Miles)" in home
    assert (tmp_path / "site" / "rl" / "data.js").read_text().startswith("// Written by rl_e2e/report.py")
    hidden = ["--data", str(data), "--out", str(tmp_path / "hidden"), "--commit", SHA, "--hide", "rl"]
    assert build_site.main(hidden) == 0
    assert "rl/index.html" not in (tmp_path / "hidden" / "index.html").read_text()


# ------------------------------------------------------------------ triage in the tested repository


@pytest.mark.parametrize(
    ("path", "score"),
    [
        ("benchmarks/rl_e2e/recipes/rl_e2e.yaml", 60),
        ("benchmarks/rl_e2e/gates/g3_verdict.py", 60),
        (".github/workflows/rl-daily-ci.yaml", 60),
        (".github/scripts/safe_gpu_job.py", 60),
        ("benchmarks/rl_e2e/README.md", 0),
        ("benchmarks/e2e_perf/plan.py", 0),
        (".github/workflows/e2e-perf-ci.yaml", 0),
        ("tests/benchmarks/rl_e2e/test_track_b.py", 0),
    ],
)
def test_a_commit_to_the_runs_own_code_recipe_or_workflow_is_a_suspect(path, score):
    """The bench lives in the repository it tests: a commit that changes what is run, or what it is held to, can
    turn the daily run red. The other benchmarks and workflows are not what an RL engine runs."""
    commit = {
        "sha": SHA,
        "pr": 1,
        "author": "a",
        "email": "a@example.test",
        "date": "d",
        "subject": "s",
        "paths": [path],
    }
    assert triage.score_commit(commit, [], False)["score"] == score


def git(repo: Path, *args: str, at: int | None = None) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "a", "GIT_AUTHOR_EMAIL": "a@example.test", "GIT_COMMITTER_NAME": "a",
           "GIT_COMMITTER_EMAIL": "a@example.test"}  # fmt: skip
    if at is not None:
        env |= {"GIT_AUTHOR_DATE": f"{at} +0000", "GIT_COMMITTER_DATE": f"{at} +0000"}
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=env
    ).stdout.strip()


def test_without_a_green_run_the_range_is_the_day_before_the_failed_commit(tmp_path):
    """The first runs of a new section have no green run to start from: the ticket then ranks the commits of the
    24 hours before the failed one."""
    from rl_e2e import run_track_b

    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    now, made = 1_800_000_000, {}
    for name, hours_ago, path in (("old", 72, "docs/a.md"), ("before", 30, "aklr/plugins/sglang/hook.py"),
                                  ("suspect", 5, "aklr/plugins/sglang/weight_epoch.py"), ("failed", 0, "docs/b.md")):  # fmt: skip
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(name)
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", f"{name} (#{hours_ago + 1})", at=now - hours_ago * 3600)
        made[name] = git(repo, "rev-parse", "HEAD")
    history = triage.Git(str(repo))
    assert history.day_before(made["failed"]) == made["before"]
    assert [c["sha"] for c in history.commits(made["before"], made["failed"])] == [
        made["failed"],
        made["suspect"],
    ]
    assert history.day_before(made["old"]) is None  # the history does not go back a day
    summary = {"track": "B", "verdict": "FAIL", "model_id": "qwen35-35b-a3b", "aiter_mode": "stack",
               "fingerprint": {"failed_legs": ["e2e"], "failed_checks": ["e2e:3_weight_epochs_and_no_traceback"],
                               "lifecycle_errors": ["the weight epoch did not move"]}}  # fmt: skip
    args = SimpleNamespace(last_green=None, aklr_root=str(repo), aklr_sha=made["failed"])
    run_track_b.write_triage(summary, args, tmp_path)
    assert not (tmp_path / "triage_error.txt").exists(), (tmp_path / "triage_error.txt").read_text()
    result = json.loads((tmp_path / "triage.json").read_text())
    assert result["commits_listed"] is True and "24 hours before the failed commit" in result["range_basis"]
    assert [s["sha"] for s in result["suspects"]] == [made["suspect"]]
    assert "Range: no green run on record" in (tmp_path / "triage_ticket.md").read_text()


def test_a_nodes_number_is_not_published():
    dirty = {"node": "mi355x-whitelist-123", "env": {"node_tag": "mi355x-safe-0456"}, "kept": "mi355x-8gpu"}
    assert report.sanitize(dirty) == {
        "node": "mi355x-whitelist",
        "env": {"node_tag": "mi355x-safe"},
        "kept": "mi355x-8gpu",
    }


def test_the_tickets_retest_is_the_daily_workflows_manual_run(tmp_path):
    inputs = triggers(workflow("rl-daily-ci.yaml"))["workflow_dispatch"]["inputs"]
    failure = {"failed_legs": ["e2e"]}
    summary = {"track": "B", "model_id": "qwen35-35b-a3b", "aiter_mode": "stack"}
    commands = triage.retest_commands(
        summary, failure, SHA, None, slug="AMD-AGI/AKLR", workflow="rl-daily-ci.yaml"
    )
    (dispatch,) = [line for line in commands if line.startswith("gh workflow run")]
    assert dispatch.startswith("gh workflow run rl-daily-ci.yaml --repo AMD-AGI/AKLR --ref main ")
    given = dict(pair.split("=", 1) for pair in re.findall(r"-f (\S+)", dispatch))
    assert set(given) <= set(inputs) and given["ref"] == SHA
    assert given["stages"] in inputs["stages"]["options"]


# ------------------------------------------------------------------ the SaFE job's resources


def test_a_job_that_says_nothing_gets_the_whole_node_as_before():
    resources = script("safe_gpu_job").Deployment.resources
    whole = {
        "replica": 1,
        "gpu": "8",
        "cpu": "96",
        "memory": "512Gi",
        "sharedMemory": "64Gi",
        "ephemeralStorage": "300Gi",
    }
    assert resources({}) == whole
    # a variable set and left empty, as a repository variable that is not defined
    assert resources({"SAFE_GPU": "", "SAFE_MEMORY": "", "SAFE_CPU": ""}) == whole
    assert resources({"SAFE_MEMORY": "1900Gi"}) == whole | {"memory": "1900Gi"}


@pytest.mark.parametrize(
    ("gpu", "cpu", "memory", "shared"), [("2", "24", "128Gi", "16Gi"), ("4", "48", "256Gi", "32Gi")]
)
def test_a_slice_of_a_node_takes_its_share_of_the_cpus_and_memory(gpu, cpu, memory, shared):
    resources = script("safe_gpu_job").Deployment.resources({"SAFE_GPU": gpu})
    assert (resources["gpu"], resources["cpu"], resources["memory"], resources["sharedMemory"]) == (
        gpu,
        cpu,
        memory,
        shared,
    )
    assert resources["ephemeralStorage"] == "300Gi"  # a disk is not a card's


def test_an_amount_named_outright_stands_in_a_slice_too():
    resources = script("safe_gpu_job").Deployment.resources(
        {"SAFE_GPU": "4", "SAFE_CPU": "192", "SAFE_SHARED_MEMORY": "256Gi", "SAFE_EPHEMERAL_STORAGE": "400Gi"}
    )
    assert resources == {"replica": 1, "gpu": "4", "cpu": "192", "memory": "256Gi", "sharedMemory": "256Gi", "ephemeralStorage": "400Gi"}  # fmt: skip


@pytest.mark.parametrize(
    ("env", "said"),
    [
        ({"SAFE_GPU": "3"}, "SAFE_GPU must be one of 2, 4, 8"),
        ({"SAFE_GPU": "16"}, "SAFE_GPU must be one of 2, 4, 8"),
        ({"SAFE_MEMORY": "512"}, "SAFE_MEMORY must be a whole number of Gi or Ti"),
        ({"SAFE_CPU": "0"}, "SAFE_CPU must be a whole number of CPUs"),
        ({"SAFE_SHARED_MEMORY": "1.5Gi"}, "SAFE_SHARED_MEMORY must be a whole number of Gi or Ti"),
    ],
)
def test_resources_that_do_not_read_are_refused(env, said):
    with pytest.raises(ValueError, match=said):
        script("safe_gpu_job").Deployment.resources(env)


# ------------------------------------------------------------------ what a pod's script does before its run


def pod(tmp_path: Path, body: str, **env: str) -> subprocess.CompletedProcess:
    """A script that sources runners/pod_setup.sh, as a workflow's GPU step is, with the places it reads."""
    for name in ("state", "reports", "shared", "hub"):
        (tmp_path / name).mkdir(exist_ok=True)
    places = {
        "RL_BENCH": str(BENCH),
        "RL_STATE": str(tmp_path / "state"),
        "RL_LOCAL": str(tmp_path / "state" / "local"),
        "RL_OUT": str(tmp_path / "state" / "out"),
        "REPORTS": str(tmp_path / "reports"),
        "RL_SHARED": str(tmp_path / "shared"),
        "RL_HF_HUB": str(tmp_path / "hub"),
        # the interpreter of this test run stands for the image's python3
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
    }
    setup = f'set -euo pipefail\n. "{POD_SETUP}"\nmkdir -p "$RL_LOCAL/datasets" "$RL_OUT"\n'
    return subprocess.run(["bash", "-c", setup + body], capture_output=True, text=True, env={**places, **env})


def test_a_pod_reads_a_models_weights_data_and_eval_sets_from_the_recipe(tmp_path):
    done = pod(tmp_path, 'rl_model qwen35-35b-a3b\necho "$RL_MODEL_REPO $RL_MODEL_REV $RL_MODEL_NAME"\n'
               'echo "$RL_DATASET_SHA256 $RL_PAIR_EVAL $RL_LONG_EVAL"\n')  # fmt: skip
    model = yaml.safe_load(RECIPE.read_text())["models"]["qwen35-35b-a3b"]
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == [
        model["weights"]["repo"], model["weights"]["revision"], model["name"], model["dataset"]["sha256"],
        model["track_b"]["e2e"]["eval"]["sets"], model["convergence"]["eval"]["sets"]]  # fmt: skip
    assert pod(tmp_path, "rl_model no-such-model\n").returncode == 2


def test_the_checkpoint_is_copied_from_the_pinned_snapshot_of_the_shared_hub(tmp_path):
    snapshot = tmp_path / "hub" / "models--Org--Model" / "snapshots" / "rev1"
    (tmp_path / "hub" / "models--Org--Model" / "blobs").mkdir(parents=True)
    snapshot.mkdir(parents=True)
    (tmp_path / "hub" / "models--Org--Model" / "blobs" / "b1").write_bytes(b"weights" * 1000)
    (snapshot / "model.safetensors").symlink_to("../../blobs/b1")
    (snapshot / "config.json").write_text("{}")
    done = pod(tmp_path, "rl_stage_model Org/Model rev1 Model\n")
    assert done.returncode == 0, done.stderr
    local = tmp_path / "state" / "local" / "Model"
    assert (local / "model.safetensors").read_bytes() == b"weights" * 1000 and not (
        local / "model.safetensors"
    ).is_symlink()
    missing = pod(tmp_path, "rl_stage_model Org/Model rev2 Model\n")
    assert (
        missing.returncode == 75
        and "prefill the shared HF hub cache with Org/Model at rev2" in missing.stderr
    )


def test_the_training_set_must_be_the_one_the_recipe_names(tmp_path):
    import hashlib

    data = tmp_path / "shared" / "datasets" / "dapo-math-17k"
    data.mkdir(parents=True)
    (data / "dapo-math-17k.jsonl").write_text('{"prompt": "1 + 1"}\n')
    digest = hashlib.sha256((data / "dapo-math-17k.jsonl").read_bytes()).hexdigest()
    assert pod(tmp_path, f"rl_stage_datasets {digest}\n").returncode == 0
    assert (tmp_path / "state" / "local" / "datasets" / "dapo-math-17k" / "dapo-math-17k.jsonl").is_file()
    other = pod(tmp_path, f"rl_stage_datasets {'0' * 64}\n")
    assert other.returncode == 1 and "is not the one the recipe names" in other.stderr


def test_the_results_go_back_whole_and_the_logs_as_tails(tmp_path):
    out = tmp_path / "state" / "out"
    (out / "e2e").mkdir(parents=True)
    (out / "track_b_summary.json").write_text('{"verdict": "PASS"}')
    (out / "e2e" / "arm.log").write_bytes(
        os.urandom(6 * 2**20)
    )  # does not compress: past what the pod's log holds
    (out / "gpu_util_job.log").write_text("1 50.0 50.0\n")
    (out / "weights.bin").write_bytes(b"0" * 100)
    done = pod(tmp_path, "rl_return\n")
    assert done.returncode == 0, done.stderr
    back = tmp_path / "reports" / "rl"
    assert json.loads((back / "track_b_summary.json").read_text()) == {"verdict": "PASS"}
    assert (back / "gpu_util_job.log").read_text() == "1 50.0 50.0\n" and not (back / "weights.bin").exists()
    kept = (back / "e2e" / "arm.log").read_bytes()
    assert 0 < len(kept) <= 2**20 and (out / "e2e" / "arm.log").read_bytes().endswith(kept)


def test_a_commit_to_test_that_is_no_full_sha_is_refused(tmp_path):
    done = pod(tmp_path, 'RL_SRC=$PWD\nrl_aklr "main; rm -rf /"\n')
    assert done.returncode == 2 and "must be a full SHA" in done.stderr


def test_the_gpu_logger_writes_a_line_a_minute_as_the_run_reads_it(tmp_path):
    from rl_e2e import run_track_b

    for card, busy in (("renderD128", 80), ("renderD129", 40)):
        (tmp_path / "sys" / card / "device").mkdir(parents=True)
        (tmp_path / "sys" / card / "device" / "gpu_busy_percent").write_text(f"{busy}\n")
        (tmp_path / "dev").mkdir(exist_ok=True)
        (tmp_path / "dev" / card).touch()
    watched = subprocess.Popen(["sleep", "2.5"])
    settings = {"GPU_UTIL_SYSFS": str(tmp_path / "sys"), "GPU_UTIL_DEV": str(tmp_path / "dev"), "GPU_UTIL_SAMPLE": "1", "GPU_UTIL_PERIOD": "1"}  # fmt: skip
    logger = subprocess.Popen(
        ["bash", str(BENCH / "runners" / "gpu_util_log.sh"), str(tmp_path / "util.log"), str(watched.pid)],
        env={**os.environ, **settings},
    )
    watched.wait()  # reaped: the logger sees its job gone
    assert logger.wait(timeout=30) == 0
    read = run_track_b.gpu_util(str(tmp_path / "util.log"), {})
    assert read["status"] == "MEASURED" and read["cards"] == 2 and read["mean_pct_so_far"] == 60.0
    assert re.fullmatch(r"mean GPU use 60\.0% over \d+ min", read["logger_final_line"])


# ------------------------------------------------------------------ the workflows and the code they call


def pod_steps():
    """The steps a workflow hands to a GPU node: (workflow, job id, job, step)."""
    for name in ("ci.yaml", *RL_WORKFLOWS):
        loaded = workflow(name)
        for job_id, job, step in steps(loaded):
            if "gpu_job.sh {0}" in str(step.get("shell", "")) and "pod_setup.sh" in step.get("run", ""):
                yield name, loaded, job_id, job, step


def test_every_rl_pod_script_sources_the_setup_and_calls_only_what_it_defines():
    defined = set(re.findall(r"^(rl_\w+)\(\) \{", POD_SETUP.read_text(), re.M))
    found = list(pod_steps())
    assert {(name, job_id) for name, _, job_id, _, _ in found} == {
        ("ci.yaml", "rl-mechanism-gate"),
        ("rl-daily-ci.yaml", "run"),
        ("rl-daily-ci.yaml", "pruned-smoke"),
        ("rl-convergence-ci.yaml", "run"),
    }
    for name, _loaded, job_id, _job, step in found:
        called = set(re.findall(r"\b(rl_[a-z_]+)\b", re.sub(r"\$\{?RL_\w+", "", step["run"])))
        assert called <= defined, (name, job_id, called - defined)
        assert step["run"].index("rl_stage_stack") < step["run"].index("rl_miles_compat"), (name, job_id)


def test_a_pod_is_passed_every_variable_its_script_reads():
    """The pod gets PASS_ENV's variables and no other of the runner's: one the script reads and the step does not
    pass is empty on the node."""
    setup = POD_SETUP.read_text()
    made_on_the_node = set(re.findall(r"\b(RL_[A-Z0-9_]+)=", setup))
    for line in re.findall(r"^\s*read -r (.+?) <<<", setup, re.M):  # what rl_model reads from the recipe
        made_on_the_node |= set(line.split())
    for name, loaded, job_id, job, step in pod_steps():
        passed = set(step["env"]["PASS_ENV"].split())
        given = set(loaded.get("env") or {}) | set(job.get("env") or {}) | set(step["env"])
        # set by an earlier step through GITHUB_ENV
        given |= set(re.findall(r'echo "([A-Z_]+)=', "".join(s.get("run", "") for s in job["steps"])))
        given |= {"GITHUB_RUN_ID"}  # the runner's own
        assert passed <= given, (name, job_id, passed - given)
        read = set(re.findall(r"\$\{?((?:RL_|IMAGE|BASE|GITHUB_RUN_ID)\w*)", step["run"]))
        assert read - made_on_the_node <= passed, (name, job_id, read - made_on_the_node - passed)
        assert {"RL_SHARED"} <= passed, (name, job_id)


def test_the_rl_workflows_are_the_ones_the_site_deploys_after():
    site = workflow("site.yaml")
    listed = triggers(site)["workflow_run"]["workflows"]
    condition = site["jobs"]["build"]["if"]
    for name in RL_WORKFLOWS:
        assert workflow(name)["name"] in listed and workflow(name)["name"] in condition
    assert "AKLR_RL_E2E_DISPLAY_ENABLED" in json.dumps(site) and "--hide rl" in json.dumps(site)
    render = workflow("site-render.yaml")
    assert "rl" in triggers(render)["workflow_dispatch"]["inputs"]["sections"]["options"]
    assert "python3 -m rl_e2e report manifest" in render["jobs"]["rl"]["steps"][-1]["run"]


def test_the_daily_run_is_scheduled_gated_and_only_its_scheduled_run_publishes():
    daily = workflow("rl-daily-ci.yaml")
    assert set(triggers(daily)) == {"schedule", "workflow_dispatch"}
    assert set(triggers(daily)["workflow_dispatch"]["inputs"]) == {
        "ref", "stages", "enable_kineto", "eval_before_train", "measured_dir", "pruned_smoke_models"}  # fmt: skip
    gate = json.dumps(daily["jobs"]["schedule-gate"])
    assert "AKLR_RL_DAILY_SCHEDULE_ENABLED" in gate and "AKLR_RL_DAILY_SCHEDULE_CRON" in gate
    publish = daily["jobs"]["publish"]
    assert "github.event_name == 'schedule'" in publish["if"] and "refs/heads/main" in publish["if"]
    assert publish["environment"] == "rl-e2e-bot"
    # one whole node, in CI's own workspace, with the shared storage read-only
    (run,) = [
        step
        for _, _, job_id, _, step in pod_steps()
        if job_id == "run" and 'run_track_b.py" run' in step["run"]
    ]
    assert (
        run["env"]["SAFE_WORKSPACE"] == "crusoe-hyperloom-cicd"
        and run["env"]["SAFE_WORKSPACE_STORAGE"] == "readonly"
    )
    assert "SAFE_GPU" not in run["env"] and 150 <= int(run["env"]["TIMEOUT_MINUTES"]) < 180
    # a re-test of a commit whose kernels are not measured yet serves from its own validation run
    assert (
        "RL_MEASURED" in run["env"]["PASS_ENV"].split() and '--measured-dir "$RL_MEASURED_DIR"' in run["run"]
    )


def test_no_rl_workload_is_given_more_than_three_hours():
    """SAFE_TIMEOUT_MINUTES is the workload's own limit (safe_gpu_job.py hands it to SaFE as `timeout`), and the
    pod's limit lies inside it."""

    def minutes(value) -> list[int]:
        # a number, or the values of an expression `cond && 'a' || 'b'`
        return [
            int(number)
            for number in re.findall(r"(?:&&|\|\|) '(\d+)'|^(\d+)$", str(value))
            for number in number
            if number
        ]

    found = list(pod_steps())
    assert len(found) == 4
    for name, _loaded, job_id, job, step in found:
        env = {**(job.get("env") or {}), **step["env"]}
        workload, pod_limit = minutes(env["SAFE_TIMEOUT_MINUTES"]), minutes(env["TIMEOUT_MINUTES"])
        assert workload and max(workload) <= 180, (name, job_id, workload)
        assert len(workload) == len(pod_limit) and all(p < w for p, w in zip(pod_limit, workload)), (
            name,
            job_id,
        )


def test_the_new_workflows_reference_every_action_by_commit():
    for name in RL_WORKFLOWS:
        for job_id, _job, step in steps(workflow(name)):
            if "uses" in step:
                assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", step["uses"]), (name, job_id, step["uses"])


def test_a_validation_run_is_served_from_only_if_it_measured_the_commit_under_test(tmp_path):
    run = tmp_path / "shared" / "validation-report"
    schema = run / "schemas" / "aklr" / "plugins" / "x" / "impls" / "flydsl" / "s" / "0000000000000001.json"
    schema.parent.mkdir(parents=True)
    schema.write_text("{}")
    (run / "report.json").write_text(json.dumps({"head_sha": SHA, "base_sha": None}))
    body = f'RL_AKLR_SHA={SHA}\nrl_measured_dir "{run}"\necho "served from $RL_MEASURED_DIR"\n'
    done = pod(tmp_path, body)
    assert done.returncode == 0, done.stderr
    local = tmp_path / "state" / "local" / "measured" / "schemas"
    assert f"served from {local}" in done.stdout and (local / schema.relative_to(run / "schemas")).is_file()
    other = pod(tmp_path, f'RL_AKLR_SHA={"d" * 40}\nrl_measured_dir "{run}"\n')
    assert other.returncode == 2 and f"measured {SHA}, not the commit under test" in other.stderr
    schema.unlink()
    assert "wrote no schema" in pod(tmp_path, f'RL_AKLR_SHA={SHA}\nrl_measured_dir "{run}"\n').stderr
    assert pod(tmp_path, f'RL_AKLR_SHA={SHA}\nrl_measured_dir "{tmp_path}/none"\n').returncode == 2
    assert pod(tmp_path, f'RL_AKLR_SHA={SHA}\nrl_measured_dir "../relative"\n').returncode == 2


def test_the_long_run_is_started_by_hand_alone():
    long_run = workflow("rl-convergence-ci.yaml")
    assert set(triggers(long_run)) == {"workflow_dispatch"}
    inputs = triggers(long_run)["workflow_dispatch"]["inputs"]
    assert {"ref", "steps", "seed", "eval_set"} <= set(inputs)
    assert inputs["steps"]["options"] == ["50", "100"]
    known = sorted(path.stem for path in (BENCH / "recipes" / "eval_sets").glob("*.json"))
    assert (
        sorted(inputs["eval_set"]["options"]) == known
        and inputs["eval_set"]["default"] == "fixed_eval_math500_v2"
    )


def test_a_pull_request_gets_the_rl_checks_only_with_both_labels_and_not_as_a_draft():
    ci = workflow("ci.yaml")
    enabled = ci["env"]["AKLR_RL_ENABLED"]
    for needed in ("github.event_name == 'pull_request'", "!github.event.pull_request.draft", "'ci:rl'", "'ci:gpu'", "'ci:gpu-direct'"):  # fmt: skip
        assert needed in enabled, needed
    outputs = ci["jobs"]["code-lint"]["outputs"]
    assert {"rl_check_repeat", "rl_run_g1", "rl_run_g2_moe", "miles_image"} <= set(outputs)
    gate = ci["jobs"]["rl-mechanism-gate"]
    assert (
        gate["if"]
        == "needs.code-lint.outputs.rl_run_g1 == 'true' || needs.code-lint.outputs.rl_run_g2_moe == 'true'"
    )
    assert "rl_check_repeat == 'true'" in ci["jobs"]["rl-bench-contract"]["if"]
    # the repeat check: with a base alone, in the jobs an RL engine's kernels are validated in
    (tests,) = [step for step in ci["jobs"]["aiter-test"]["steps"] if "aklr validate" in step.get("run", "")]
    assert "RL_CHECK_REPEAT" in tests["env"]["PASS_ENV"].split()
    assert re.search(
        r"if \[\[ \$\{RL_CHECK_REPEAT:-\} == true && -n \$\{BASE:-\} && \$GITHUB_JOB != vllm-test \]\]; then\s+flags\+=\(--check-repeat\)",
        tests["run"],
    )
    # the required check waits for the RL jobs and passes them when they did not run
    required = ci["jobs"]["coverage-report"]
    assert {"rl-bench-contract", "rl-mechanism-gate"} <= set(required["needs"])
    # and a draft that carries the labels, whose RL checks did not run, is not left green
    (enforce,) = [step for step in required["steps"] if step.get("name") == "Enforce the overall CI result"]
    assert (
        "github.event.pull_request.draft" in enforce["env"]["RL_ON_A_DRAFT"]
        and "RL_ON_A_DRAFT != true" in enforce["run"]
    )
    # the gate's workload is deleted on SaFE whatever backend the pull request's labels chose for the test jobs
    assert gate["env"]["AKLR_GPU_RUNNER"] == "aklr-safe"


def test_a_run_is_ended_before_the_pods_limit_so_that_its_results_go_back(tmp_path):
    out = tmp_path / "state" / "out"
    out.mkdir(parents=True)
    body = 'trap rl_end EXIT\necho "{}" > "$RL_OUT/summary.json"\nrl_run sleep 600\n'
    done = pod(
        tmp_path, body, TIMEOUT_MINUTES="10", RL_RUN_MARGIN_S="599"
    )  # one second of a ten-minute limit
    assert done.returncode == 124, done.stderr
    assert (tmp_path / "reports" / "rl" / "summary.json").is_file() and not (
        tmp_path / "state" / "local"
    ).exists()
    # every pod's run is ended so; rl_run takes a program, never one of the setup's functions (timeout would
    # exit 127), so the pruned smoke ends its own runner through it
    setup = POD_SETUP.read_text()
    assert 'rl_run bash "$RL_BENCH/runners/run_miles_pruned_smoke.sh"' in setup
    for name, _loaded, job_id, _job, step in pod_steps():
        assert "rl_run " in step["run"] or "rl_pruned_smoke " in step["run"], (name, job_id)
        assert not re.search(r"rl_run rl_", step["run"]), (name, job_id)


def test_a_pull_request_without_the_rl_labels_is_not_held_to_the_rl_recipe(tmp_path):
    """code-lint runs for every pull request: a recipe without a pinned Miles image fails an RL pull request's
    plan, and nobody else's."""
    (plan,) = [step for step in workflow("ci.yaml")["jobs"]["code-lint"]["steps"] if step.get("id") == "rl"]

    def planned(enabled: str) -> tuple[int, str]:
        output = tmp_path / f"output_{enabled}"
        env = {"PATH": os.environ["PATH"], "AKLR_RL_ENABLED": enabled, "GITHUB_OUTPUT": str(output),
               "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"), "RUNNER_TEMP": str(tmp_path), "BASE": "", "LABELS": "[]"}  # fmt: skip
        done = subprocess.run(
            ["bash", "-ec", plan["run"]], cwd=tmp_path, env=env, capture_output=True, text=True
        )
        return done.returncode, output.read_text() if output.exists() else ""

    code, written = planned("false")  # no recipe at all in this directory
    assert code == 0 and written.splitlines() == [
        "miles_image=",
        "check_repeat=false",
        "run_g1=false",
        "run_g2_moe=false",
    ]
    code, written = planned("true")
    assert code == 1 and written.splitlines() == ["miles_image="]


def test_the_whole_miles_drift_tests_run_every_commit_where_a_runner_holds_the_image():
    ci = workflow("ci.yaml")
    job = ci["jobs"]["miles-cpu-compat"]
    assert job["if"] == "vars.AKLR_MILES_CPU_RUNNER != '' && needs.code-lint.outputs.miles_image != ''"
    assert job["runs-on"] == "${{ vars.AKLR_MILES_CPU_RUNNER }}"
    assert job["container"]["image"] == "${{ needs.code-lint.outputs.miles_image }}"
    (run,) = [step["run"] for step in job["steps"] if "run" in step]
    assert (
        "tests/plugins/sglang/test_miles_compat.py" in run and "grep -q '^SKIPPED'" in run and "exit 1" in run
    )
    required = ci["jobs"]["coverage-report"]
    assert "miles-cpu-compat" in required["needs"]
    (enforce,) = [step for step in required["steps"] if step.get("name") == "Enforce the overall CI result"]
    assert "$MILES_COMPAT == success || $MILES_COMPAT == skipped" in enforce["run"]


def test_the_plan_step_of_ci_reads_the_outputs_the_router_writes(tmp_path, monkeypatch, capsys):
    from rl_e2e.gates import run_pr_rl_gates

    output = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    diff = tmp_path / "diff.txt"
    diff.write_text("aklr/plugins/sglang/weight_epoch.py\n")
    assert run_pr_rl_gates.main(["plan", "--diff-files", str(diff), "--labels", '["ci:rl", "ci:gpu"]']) == 0
    written = dict(line.split("=", 1) for line in output.read_text().splitlines())
    outputs = workflow("ci.yaml")["jobs"]["code-lint"]["outputs"]
    for name in ("rl_run_g1", "rl_run_g2_moe"):
        (key,) = re.findall(r"steps\.rl\.outputs\.(\w+)", outputs[name])
        assert key in written, key
    assert written["run_g1"] == "true" and written["run_g2_moe"] == "false"
    capsys.readouterr()


def test_no_workflow_holds_a_whole_models_forward_pass_to_bitwise_repeatability():
    """Stated where a reader looks for it: SGLang's own BF16 forward does not repeat, and the bitwise check is one
    kernel's (`aklr validate --check-repeat`)."""
    for name in ("ci.yaml", "rl-daily-ci.yaml"):
        text = (WORKFLOWS / name).read_text()
        assert "bit for bit" in text and "does not repeat" in text, name
