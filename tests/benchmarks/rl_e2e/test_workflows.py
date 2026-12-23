# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""What reaches a GPU node: the amounts safe_gpu_job.py asks SaFE for, and the variables and functions a pod's script uses."""

import importlib.util
import os
import re
import subprocess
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
    spec = importlib.util.spec_from_file_location(
        "safe_gpu_job", REPO / ".github" / "scripts" / "safe_gpu_job.py"
    )
    safe_gpu_job = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(safe_gpu_job)
    assert safe_gpu_job.Deployment.resources(env) == safe_gpu_job.Deployment.RESOURCES | changed


@pytest.mark.parametrize(("workflow", "job"), [("ci.yaml", "rl-mechanism-gate"), ("rl-daily-ci.yaml", "run")])
def test_a_pod_script_finds_its_functions_and_is_passed_its_variables(workflow, job):
    steps = yaml.safe_load((REPO / ".github" / "workflows" / workflow).read_text())["jobs"][job]["steps"]
    (step,) = [step for step in steps if "pod_setup.sh" in step.get("run", "")]
    setup, run = POD_SETUP.read_text(), step["run"]
    assert set(re.findall(r"(?<![\w$/-])(rl_[a-z_]+)\b(?!/)", run)) - {"rl_e2e"} <= set(
        re.findall(r"^(rl_\w+)\(\) \{", setup, re.M)
    )
    set_there = set(re.findall(r"\b(RL_[A-Z0-9_]+)=", setup)) | set(" ".join(re.findall(r"^\s*read -r (.+?) <<<", setup, re.M)).split())  # fmt: skip
    read = set(re.findall(r"\$\{?((?:RL_|IMAGE|BASE|GITHUB_RUN_ID)\w*)", run))
    assert read - set_there <= set(
        step["env"]["PASS_ENV"].split()
    )  # the pod gets no other variable of the runner's


def test_a_run_past_its_limit_is_ended_and_its_results_go_back(tmp_path):
    out = tmp_path / "state" / "out"
    out.mkdir(parents=True)
    script = f'set -euo pipefail\n. "{POD_SETUP}"\ntrap rl_end EXIT\necho "{{}}" > "$RL_OUT/summary.json"\nrl_run sleep 600\n'
    env = {"PATH": os.environ["PATH"], "RL_BENCH": str(POD_SETUP.parents[1]), "RL_STATE": str(out.parent), "RL_OUT": str(out),
           "RL_LOCAL": str(tmp_path / "local"), "REPORTS": str(tmp_path / "reports"), "RL_SHARED": "/s", "RL_HF_HUB": "/h",
           "TIMEOUT_MINUTES": "10", "RL_RUN_MARGIN_S": "599"}  # fmt: skip
    done = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    assert done.returncode == 124, done.stderr
    assert (tmp_path / "reports" / "rl" / "summary.json").is_file()
