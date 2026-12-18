# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""GPU jobs take the priority a manual run, main's push or ci:priority-high on a PR sets."""

from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github/workflows"
BENCHMARKS = [("accuracy-ci.yaml", "accuracy"), ("mono-ci.yaml", "mono"), ("e2e-perf-ci.yaml", "e2e-perf")]
GPU_JOBS = [("reusable-gpu-test.yaml", "test"), ("reusable-gpu-benchmark.yaml", "benchmark")]


def load(name):
    return yaml.safe_load((WORKFLOWS / name).read_text())


@pytest.mark.parametrize("name", ["ci.yaml", *(name for name, _ in BENCHMARKS)])
def test_a_manual_run_chooses_medium_or_high(name):
    choice = load(name)[True]["workflow_dispatch"]["inputs"]["gpu_priority"]
    assert choice["type"] == "choice"
    assert (choice["options"], choice["default"]) == (["medium", "high"], "medium")


@pytest.mark.parametrize(("name", "job"), BENCHMARKS)
def test_adding_priority_high_restarts_a_labeled_benchmark_pr(name, job):
    workflow = load(name)
    for gate in (workflow["jobs"][job]["if"], workflow["concurrency"]["group"]):
        assert "github.event.label.name == 'ci:priority-high'" in gate


def test_gpu_containers_take_the_callers_priority():
    fields = {load(name)["jobs"][job]["container"]["env"]["AKLR_GPU_PRIORITY"] for name, job in GPU_JOBS}
    priority = " ".join(fields.pop().split())
    assert not fields and priority.startswith("${{ github.event.inputs.gpu_priority ||")
    assert "github.event_name == 'push'" in priority and "'ci:priority-high')) && 'high'" in priority
    assert priority.endswith("|| 'medium' }}")
    assert "priority" not in load("ci.yaml")["jobs"]["code-lint"]["env"]["GPU_ENABLED"]
