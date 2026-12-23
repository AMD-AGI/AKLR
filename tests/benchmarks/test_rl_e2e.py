# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The RL CI where it meets this repository: the command line, the planner, the site, the SaFE job's resources, a
pod's setup, and the variables and functions the workflows' scripts use. tests/benchmarks/rl_e2e/ holds the rest."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml
from rl_e2e import __main__ as cli
from rl_e2e import plan as planner
from rl_e2e import report

REPO = Path(__file__).resolve().parents[2]
BENCH = REPO / "benchmarks" / "rl_e2e"
WORKFLOWS = REPO / ".github" / "workflows"
RECIPE = BENCH / "recipes" / "rl_e2e.yaml"
POD_SETUP = BENCH / "runners" / "pod_setup.sh"
MODEL = "qwen35-35b-a3b"
SHA = "c" * 40


def script(name: str) -> ModuleType:
    """A script of .github/scripts, which is no package."""
    spec = importlib.util.spec_from_file_location(name, REPO / ".github" / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text())


def plan_args(out: Path, *more: str) -> list[str]:
    return ["--commit", SHA, "--aiter-mode", "stack", "--aiter-sha", "a" * 40, "--out", str(out), *more]


def planned(out: Path) -> dict:
    (plan_file,) = out.glob(f"{MODEL}/**/plan.json")
    return json.loads(plan_file.read_text())


# ------------------------------------------------------------------ the command line


def test_every_command_has_a_main_and_an_unknown_one_is_refused(capsys):
    assert cli.main(["no-such-command"]) == 2
    assert "plan" in capsys.readouterr().err
    for module in cli.COMMANDS.values():
        assert callable(importlib.import_module(module).main), module


@pytest.mark.parametrize(
    "path", ["run_track_b.py", "eval_sets.py", "prune_model.py", "gates/run_pr_rl_gates.py", "gates/verify_bench_contract.py"]
)  # fmt: skip
def test_a_module_started_by_its_path_finds_the_package(path, tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    done = subprocess.run(
        [sys.executable, str(BENCH / path), "--help"], capture_output=True, text=True, cwd=tmp_path, env=env
    )
    assert done.returncode == 0, done.stderr[-2000:]


# ------------------------------------------------------------------ the planner


def test_the_recipes_image_is_the_one_run_and_its_digest_is_in_the_run_key(tmp_path):
    image = yaml.safe_load(RECIPE.read_text())["image"]
    assert planner.main(plan_args(tmp_path)) == 0
    plan = planned(tmp_path)
    assert plan["image"]["run"] == image
    assert plan["run_key_parts"]["miles_image_digest"] == image.rsplit("@", 1)[1]


@pytest.mark.parametrize("image", [None, "rocm/sgl-dev:miles", "rocm/sgl-dev:miles@sha256:short"])
def test_an_image_that_is_not_pinned_by_digest_is_refused(image):
    with pytest.raises(ValueError, match="pinned by digest"):
        planner.miles_image({"image": image})


@pytest.mark.parametrize(
    ("actor", "ref", "code"),
    [
        ("Some-Reviewer", "refs/heads/main", 0),
        ("someone-else", "refs/heads/main", 1),
        ("some-reviewer", "refs/heads/topic", 1),
    ],
)
def test_a_manual_run_needs_an_allowlisted_reviewer_and_main(tmp_path, actor, ref, code):
    allowlist = tmp_path / "allowlist.yaml"
    allowlist.write_text("reviewers:\n  - some-reviewer\n")
    manual = ["--allowlist", str(allowlist), "--manual-actor", actor, "--manual-ref", ref]
    assert planner.main(plan_args(tmp_path / "plan", *manual)) == code
    assert (tmp_path / "plan").exists() == (code == 0)


def test_a_long_run_at_another_length_and_eval_set_has_its_own_recipe_and_key(tmp_path):
    long_run = ["--track", "convergence", "--arm", "off", "--seed", "1234"]
    asked = [*long_run, "--steps", "100", "--eval-set", "fixed_eval_math500_v2"]
    assert planner.main(plan_args(tmp_path / "recipe", *long_run)) == 0
    assert planner.main(plan_args(tmp_path / "asked", *asked)) == 0
    section = yaml.safe_load((tmp_path / "asked" / "rl_e2e.yaml").read_text())["models"][MODEL]["convergence"]
    assert section["steps"] == 100
    assert section["eval"]["sets"] == "recipes/eval_sets/fixed_eval_math500_v2.json"
    assert planned(tmp_path / "recipe")["run_key"] != planned(tmp_path / "asked")["run_key"]


@pytest.mark.parametrize(
    ("flags", "said"),
    [
        (["--track", "track_b", "--steps", "3"], "a long run's"),
        (["--track", "convergence", "--eval-set", "../rl_e2e"], "not a manifest of recipes/eval_sets"),
        (["--track", "convergence", "--steps", "0"], "at least one step"),
    ],
)
def test_an_override_that_is_not_a_long_runs_is_refused(tmp_path, capsys, flags, said):
    assert planner.main(plan_args(tmp_path / "plan", *flags)) == 1
    assert said in capsys.readouterr().err


# ------------------------------------------------------------------ the site


def test_a_groups_verdict_is_one_of_the_home_pages_statuses():
    assert set(report.SITE_STATUS.values()) <= set(script("build_site").STATUS_LABELS)


def test_the_site_builds_with_the_rl_section_and_can_hide_it(tmp_path):
    data = tmp_path / "site-data"
    (data / "rl" / "rl_e2e").mkdir(parents=True)
    latest = {"schema": "rl_e2e/latest/1", "groups": {"m/t/track_b": {"verdict": "PASS"}}}
    (data / "rl" / "rl_e2e" / "latest.json").write_text(json.dumps(latest))
    assert report.main(["manifest", str(data / "rl")]) == 0
    build = ["--data", str(data), "--commit", SHA]
    assert script("build_site").main([*build, "--out", str(tmp_path / "shown")]) == 0
    assert 'href="rl/index.html"' in (tmp_path / "shown" / "index.html").read_text()
    assert (tmp_path / "shown" / "rl" / "data.js").is_file()
    assert script("build_site").main([*build, "--out", str(tmp_path / "hidden"), "--hide", "rl"]) == 0
    assert "rl/index.html" not in (tmp_path / "hidden" / "index.html").read_text()


# ------------------------------------------------------------------ the SaFE job's resources

NODE = {"replica": 1, "gpu": "8", "cpu": "96", "memory": "512Gi", "sharedMemory": "64Gi", "ephemeralStorage": "300Gi"}  # fmt: skip


@pytest.mark.parametrize(
    ("env", "changed"),
    [
        ({}, {}),
        ({"SAFE_GPU": "", "SAFE_MEMORY": ""}, {}),  # a repository variable that is not set
        ({"SAFE_MEMORY": "1900Gi"}, {"memory": "1900Gi"}),
        ({"SAFE_GPU": "2"}, {"gpu": "2", "cpu": "24", "memory": "128Gi", "sharedMemory": "16Gi"}),
        (
            {"SAFE_GPU": "4", "SAFE_CPU": "192"},
            {"gpu": "4", "cpu": "192", "memory": "256Gi", "sharedMemory": "32Gi"},
        ),
    ],
)
def test_a_job_gets_the_whole_node_unless_it_names_a_slice_or_an_amount(env, changed):
    assert script("safe_gpu_job").Deployment.resources(env) == NODE | changed


@pytest.mark.parametrize("env", [{"SAFE_GPU": "3"}, {"SAFE_MEMORY": "512"}, {"SAFE_CPU": "0"}])
def test_resources_that_do_not_read_are_refused(env):
    with pytest.raises(ValueError, match=f"{next(iter(env))} must be"):
        script("safe_gpu_job").Deployment.resources(env)


# ------------------------------------------------------------------ a pod's setup


def pod(tmp_path: Path, body: str, **env: str) -> subprocess.CompletedProcess:
    """A script that sources runners/pod_setup.sh, with the places a GPU node gives it."""
    state = tmp_path / "state"
    for path in (state / "local" / "datasets", state / "out", tmp_path / "reports"):
        path.mkdir(parents=True, exist_ok=True)
    places = {
        "RL_BENCH": str(BENCH), "RL_STATE": str(state), "RL_LOCAL": str(state / "local"), "RL_OUT": str(state / "out"),
        "REPORTS": str(tmp_path / "reports"), "RL_SHARED": str(tmp_path / "shared"), "RL_HF_HUB": str(tmp_path / "hub"),
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
    }  # fmt: skip
    setup = f'set -euo pipefail\n. "{POD_SETUP}"\n'
    return subprocess.run(["bash", "-c", setup + body], capture_output=True, text=True, env={**places, **env})


def test_a_pod_reads_a_models_weights_data_and_eval_sets_from_the_recipe(tmp_path):
    done = pod(
        tmp_path, f'rl_model {MODEL}\necho "$RL_MODEL_REPO $RL_MODEL_REV $RL_DATASET_SHA256 $RL_PAIR_EVAL"\n'
    )
    model = yaml.safe_load(RECIPE.read_text())["models"][MODEL]
    assert done.stdout.split() == [
        model["weights"]["repo"],
        model["weights"]["revision"],
        model["dataset"]["sha256"],
        model["track_b"]["e2e"]["eval"]["sets"],
    ], done.stderr


def test_the_checkpoint_is_copied_from_the_pinned_snapshot(tmp_path):
    repo = tmp_path / "hub" / "models--Org--Model"
    (repo / "blobs").mkdir(parents=True)
    (repo / "blobs" / "b1").write_bytes(b"weights")
    (repo / "snapshots" / "rev1").mkdir(parents=True)
    (repo / "snapshots" / "rev1" / "model.safetensors").symlink_to("../../blobs/b1")
    done = pod(tmp_path, "rl_stage_model Org/Model rev1 Model\n")
    assert done.returncode == 0, done.stderr
    copied = tmp_path / "state" / "local" / "Model" / "model.safetensors"
    assert copied.read_bytes() == b"weights" and not copied.is_symlink()
    assert "prefill the shared HF hub cache" in pod(tmp_path, "rl_stage_model Org/Model rev2 Model\n").stderr


def test_the_training_set_must_be_the_one_the_recipe_names(tmp_path):
    data = tmp_path / "shared" / "datasets" / "dapo-math-17k" / "dapo-math-17k.jsonl"
    data.parent.mkdir(parents=True)
    data.write_text('{"prompt": "1 + 1"}\n')
    assert (
        pod(tmp_path, f"rl_stage_datasets {hashlib.sha256(data.read_bytes()).hexdigest()}\n").returncode == 0
    )
    assert "is not the one the recipe names" in pod(tmp_path, f"rl_stage_datasets {'0' * 64}\n").stderr


def test_only_a_validation_run_of_the_commit_under_test_is_served_from(tmp_path):
    run = tmp_path / "shared" / "validation-report"
    (run / "schemas").mkdir(parents=True)
    (run / "schemas" / "0000000000000001.json").write_text("{}")
    (run / "report.json").write_text(json.dumps({"head_sha": SHA}))
    done = pod(tmp_path, f'RL_AKLR_SHA={SHA}\nrl_measured_dir "{run}"\nls "$RL_MEASURED_DIR"\n')
    assert "0000000000000001.json" in done.stdout, done.stderr
    other = pod(tmp_path, f'RL_AKLR_SHA={"d" * 40}\nrl_measured_dir "{run}"\n')
    assert other.returncode == 2 and "not the commit under test" in other.stderr


def test_a_run_past_its_limit_is_ended_and_its_results_go_back(tmp_path):
    body = 'trap rl_end EXIT\necho "{}" > "$RL_OUT/summary.json"\nrl_run sleep 600\n'
    done = pod(tmp_path, body, TIMEOUT_MINUTES="10", RL_RUN_MARGIN_S="599")
    assert done.returncode == 124, done.stderr
    assert (tmp_path / "reports" / "rl" / "summary.json").is_file()


def test_long_logs_go_back_as_tails_and_weights_not_at_all(tmp_path):
    out = tmp_path / "state" / "out"
    out.mkdir(parents=True)
    log = os.urandom(6 * 2**20)  # does not compress: past what the pod's log holds
    (out / "arm.log").write_bytes(log)
    (out / "weights.bin").write_bytes(b"0")
    assert pod(tmp_path, "rl_return\n").returncode == 0
    kept = (tmp_path / "reports" / "rl" / "arm.log").read_bytes()
    assert 0 < len(kept) <= 2**20 and log.endswith(kept)
    assert not (tmp_path / "reports" / "rl" / "weights.bin").exists()


@pytest.mark.parametrize(("busy", "said"), [(80, "mean GPU use 80.0%"), (0, "idle 1 min: stopping")])
def test_the_gpu_logger_writes_the_use_and_ends_an_idle_job(tmp_path, busy, said):
    card = tmp_path / "sys" / "renderD128" / "device"
    card.mkdir(parents=True)
    (card / "gpu_busy_percent").write_text(f"{busy}\n")
    for touched in ("dev/renderD128", "testing"):
        (tmp_path / touched).parent.mkdir(exist_ok=True)
        (tmp_path / touched).touch()
    settings = {"GPU_UTIL_SYSFS": str(tmp_path / "sys"), "GPU_UTIL_DEV": str(tmp_path / "dev"), "GPU_UTIL_SAMPLE": "1", "GPU_UTIL_PERIOD": "1"}  # fmt: skip
    job = subprocess.Popen(["sleep", "2.5" if busy else "60"])
    logger = subprocess.Popen(
        ["bash", str(BENCH / "runners" / "gpu_util_log.sh"), str(tmp_path / "util.log"), str(job.pid), str(tmp_path / "testing"), "1"],
        env={**os.environ, **settings},
    )  # fmt: skip
    assert job.wait(timeout=30) == (0 if busy else -15)
    assert logger.wait(timeout=30) == 0
    assert said in (tmp_path / "util.log").read_text()


# ------------------------------------------------------------------ the workflows' scripts


def pod_steps():
    """The steps a workflow hands to a GPU node with the RL setup: (name, workflow, job, step)."""
    for name in ("ci.yaml", "rl-daily-ci.yaml", "rl-convergence-ci.yaml"):
        loaded = workflow(name)
        for job_id, job in loaded["jobs"].items():
            for step in job.get("steps") or ():
                if isinstance(step, dict) and "pod_setup.sh" in step.get("run", ""):
                    yield pytest.param(loaded, job, step, id=f"{name}:{job_id}")


@pytest.mark.parametrize(("loaded", "job", "step"), list(pod_steps()))
def test_a_pod_script_finds_its_functions_and_variables_and_fits_three_hours(loaded, job, step):
    setup, run = POD_SETUP.read_text(), step["run"]
    functions = set(re.findall(r"^(rl_\w+)\(\) \{", setup, re.M))
    assert set(re.findall(r"(?<![\w$/-])(rl_[a-z_]+)\b(?!/)", run)) - {"rl_e2e"} <= functions
    # the pod gets PASS_ENV's variables and no other of the runner's
    passed = set(step["env"]["PASS_ENV"].split())
    by_earlier_steps = set(re.findall(r'echo "([A-Z_]+)=', "".join(s.get("run", "") for s in job["steps"])))
    given = {
        *(loaded.get("env") or {}),
        *(job.get("env") or {}),
        *step["env"],
        *by_earlier_steps,
        "GITHUB_RUN_ID",
    }
    assert passed <= given
    by_setup = set(re.findall(r"\b(RL_[A-Z0-9_]+)=", setup))
    by_setup |= set(" ".join(re.findall(r"^\s*read -r (.+?) <<<", setup, re.M)).split())
    read = set(re.findall(r"\$\{?((?:RL_|IMAGE|BASE|GITHUB_RUN_ID)\w*)", run))
    assert read - by_setup <= passed
    limits = {**(job.get("env") or {}), **step["env"]}
    minutes = [
        int(n) for n in re.findall(r"\b\d{2,3}\b", str(limits["SAFE_TIMEOUT_MINUTES"]).split("&&")[-1])
    ]
    assert minutes and max(minutes) <= 180


@pytest.mark.parametrize(("enabled", "code"), [("false", 0), ("true", 1)])
def test_a_recipe_without_an_image_fails_only_an_rl_pull_requests_plan(tmp_path, enabled, code):
    (plan,) = [step for step in workflow("ci.yaml")["jobs"]["code-lint"]["steps"] if step.get("id") == "rl"]
    output = tmp_path / "output"
    env = {"PATH": os.environ["PATH"], "AKLR_RL_ENABLED": enabled, "GITHUB_OUTPUT": str(output),
           "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"), "RUNNER_TEMP": str(tmp_path), "BASE": "", "LABELS": "[]"}  # fmt: skip
    done = subprocess.run(["bash", "-ec", plan["run"]], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert done.returncode == code
    assert ("run_g1=false" in output.read_text()) == (code == 0)
