# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""What reaches a GPU node: the amounts safe_gpu_job.py asks SaFE for, and the variables and functions a pod's script
uses."""

import configparser
import importlib.util
import os
import re
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
POD_SETUP = REPO / "benchmarks" / "rl_e2e" / "runners" / "pod_setup.sh"


@pytest.mark.parametrize(
    ("env", "changed"),
    [
        ({"SAFE_GPU": ""}, {}),  # a repository variable that is not set: the whole node
        ({"SAFE_GPU": "2"}, {"gpu": "2", "cpu": "24", "memory": "128Gi", "sharedMemory": "16Gi"}),
        ({"SAFE_MEMORY": "1900Gi"}, {"memory": "1900Gi"}),
    ],
)
def test_a_job_gets_the_whole_node_unless_it_names_a_slice_or_an_amount(env, changed):
    file = REPO / ".github" / "scripts" / "safe_gpu_job.py"
    spec = importlib.util.spec_from_file_location("safe_gpu_job", file)
    safe_gpu_job = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(safe_gpu_job)
    assert safe_gpu_job.Deployment.resources(env) == safe_gpu_job.Deployment.RESOURCES | changed


@pytest.mark.parametrize(("workflow", "job"), [("ci.yaml", "rl-mechanism-gate"), ("rl-daily-ci.yaml", "run")])
def test_a_pod_script_finds_its_functions_and_is_passed_its_variables(workflow, job):
    steps = yaml.safe_load((REPO / ".github" / "workflows" / workflow).read_text())["jobs"][job]["steps"]
    (step,) = [step for step in steps if "pod_setup.sh" in step.get("run", "")]
    setup, run = POD_SETUP.read_text(), step["run"]
    called = set(re.findall(r"(?<![\w$/-])(rl_[a-z_]+)\b(?!/)", run)) - {"rl_e2e"}
    assert called <= set(re.findall(r"^(rl_\w+)\(\) \{", setup, re.M))
    read_in = " ".join(re.findall(r"^\s*read -r (.+?) <<<", setup, re.M)).split()
    set_there = {*re.findall(r"\b(RL_[A-Z0-9_]+)=", setup), *read_in}
    used = set(re.findall(r"\$\{?((?:RL_|IMAGE|BASE|GITHUB_RUN_ID)\w*)", run))
    # the pod gets no other variable of the runner's
    assert used - set_there <= set(step["env"]["PASS_ENV"].split())


def test_the_entry_points_that_stand_for_an_installed_aklr_are_its_own():
    (file,) = POD_SETUP.parent.glob("aklr_site/*.dist-info/entry_points.txt")
    held = configparser.ConfigParser()
    held.read(file)
    own = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["entry-points"]
    assert held.sections() == ["sglang.srt.plugins", "aiter.plugins"]
    assert all(dict(held[group]) == own[group] for group in held.sections())


def test_a_run_past_its_limit_is_ended_and_its_results_go_back(tmp_path):
    out = tmp_path / "state" / "out"
    out.mkdir(parents=True)
    script = f"""
        set -euo pipefail
        . "{POD_SETUP}"
        trap rl_end EXIT
        echo "{{}}" > "$RL_OUT/summary.json"
        rl_run sleep 600
    """
    env = {
        "PATH": os.environ["PATH"],
        "RL_STATE": str(out.parent),
        "RL_OUT": str(out),
        "RL_LOCAL": str(tmp_path / "local"),
        "REPORTS": str(tmp_path / "reports"),
        "TIMEOUT_MINUTES": "10",
        "RL_RUN_MARGIN_S": "599",
    }
    done = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    assert done.returncode == 124, done.stderr
    assert (tmp_path / "reports" / "rl" / "summary.json").is_file()
