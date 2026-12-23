# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Triage: which commits of a range a red run's fingerprint points at, and the ticket."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from rl_e2e import run_track_b, triage

DAILY_WORKFLOW = Path(__file__).resolve().parents[3] / ".github" / "workflows" / "rl-daily-ci.yaml"
GDN_FORWARD = "sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward"
GEMM = "aklr/plugins/aiter/provider/gemm"
MOE = "aklr/plugins/aiter/provider/fused_moe"
QWEN = "aklr/plugins/sglang/models/qwen3_5"
# An AKLR-shaped tree: contracts and routes are declared once, and a README that names one declares nothing.
FILES = {
    f"{QWEN}/api.py": f'@sglang_route(\n    "{GDN_FORWARD}", versions=("1.0.0",)\n)\n',
    "aklr/plugins/aiter/README.md": "An op is one computation, such as a 16-bit gemm (`gemm@1.0`).\n",
    "aklr/plugins/aiter/provider/__init__.py": "\n",
    f"{GEMM}/contract.py": 'GEMM = OpContract(\n    contract_id="gemm@1.0",\n)\n',
    f"{GEMM}/selector.py": "\n",
    f"{GEMM}/impls/flydsl/gemm_m4096/k.json": '{\n  "contract_id": "gemm@1.0"\n}\n',
    f"{GEMM}/impls/flydsl/gemm_n64/k.json": '{\n  "contract_id": "gemm@1.0"\n}\n',
    f"{MOE}/impls/flydsl/fused_moe_e256/k.json": '{\n  "contract_id": "fused_moe@1.0"\n}\n',
    "aklr/plugins/sglang/hook.py": "\n",
    "aklr/plugins/sglang/weight_epoch.py": "\n",
}
SERVED = [{"contract": "gemm@1.0", "kernel_refs": ["flydsl:gemm_m4096:aaaaaaaaaaaa"]}]
RED_LINE = {
    "leg": "e2e",
    "metric": "train_rollout_kl",
    "limit": {"on_max": 0.0003},
    "by_step": {"on": 0.0004},
}


@pytest.fixture
def history(tmp_path):
    """A repository with a green commit, and `merge(number, *paths)` to add a pull request after it."""
    repo = tmp_path / "aklr"

    def git(*args: str, at: int | None = None) -> str:
        env = {**os.environ, "GIT_AUTHOR_NAME": "a", "GIT_AUTHOR_EMAIL": "a@example.test",
               "GIT_COMMITTER_NAME": "a", "GIT_COMMITTER_EMAIL": "a@example.test"}  # fmt: skip
        if at is not None:
            env |= {"GIT_AUTHOR_DATE": f"{at} +0000", "GIT_COMMITTER_DATE": f"{at} +0000"}
        done = subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True, env=env
        )
        return done.stdout.strip()

    def merge(number: int, *paths: str, at: int | None = None) -> str:
        for path in paths:
            (repo / path).parent.mkdir(parents=True, exist_ok=True)
            with open(repo / path, "a") as file:
                file.write(f"# change {number}\n")
        git("add", "-A")
        git("commit", "-q", "-m", f"change (#{number})", at=at)
        return git("rev-parse", "HEAD")

    repo.mkdir()
    git("init", "-q", "-b", "main")
    for path, text in FILES.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)
    green = merge(1, "docs/env.md", at=1_800_000_000 - 72 * 3600)
    return SimpleNamespace(repo=repo, green=green, merge=merge)


def red_run(**fingerprint) -> dict:
    blank = dict.fromkeys(("failed_checks", "hook_errors", "provider_errors", "weight_update_errors",
                           "metrics_out_of_line", "expected_ops_errors", "served", "fallback"), [])  # fmt: skip
    prints = {**blank, "failed_legs": ["e2e"], "routes": {}, **fingerprint}
    return {
        "track": "B",
        "verdict": "FAIL",
        "aiter_mode": "stack",
        "node": "mi355x-safe",
        "fingerprint": prints,
    }


def triaged(history, summary: dict, failed: str) -> dict:
    git = triage.Git(str(history.repo))
    commits = git.commits(history.green, failed)
    return triage.triage(summary, commits, git=git, last_green=history.green, failed=failed)


def ranked(result: dict) -> list[tuple[int, int]]:
    return [(s["pr"], s["score"]) for s in result["suspects"]]


def test_a_red_line_points_at_the_commit_that_changed_the_served_kernel(history):
    history.merge(10, "aklr/plugins/aiter/README.md")
    history.merge(11, "aklr/plugins/vllm/api.py")
    history.merge(12, f"{MOE}/impls/flydsl/fused_moe_e256/k.json")
    history.merge(13, f"{GEMM}/impls/flydsl/gemm_n64/k.json")
    culprit = history.merge(14, f"{GEMM}/impls/flydsl/gemm_m4096/k.json")
    failed = history.merge(15, "tests/test_x.py")
    result = triaged(history, red_run(served=SERVED, metrics_out_of_line=[RED_LINE]), failed)
    assert result["failure"]["kinds"] == ["operator"] and result["verdict"] == "single_suspect"
    assert ranked(result) == [(14, 100)] and result["suspects"][0]["sha"] == culprit
    aside = {c["pr"]: c["set_aside"] for c in result["set_aside"]}
    assert set(aside) == {10, 11, 12, 13, 15}
    assert "did not run" in aside[12] and "did not run" in aside[13] and "outside the RL path" in aside[10]
    assert "**One suspect: PR #14 by a**" in result["ticket_md"]
    assert result["ticket_md"].count("gh workflow run") == 1 and f"-f ref={culprit}" in result["ticket_md"]


def test_the_code_of_a_served_contract_is_the_failures_as_its_kernel_is(history):
    history.merge(20, f"{GEMM}/selector.py")
    failed = history.merge(21, "aklr/plugins/aiter/provider/__init__.py")
    result = triaged(history, red_run(served=SERVED, metrics_out_of_line=[RED_LINE]), failed)
    assert ranked(result) == [(20, 100), (21, 60)]


def test_an_expected_operator_that_was_not_served_is_an_operators_failure(history):
    failed = history.merge(25, f"{GEMM}/selector.py")
    error = "e2e: gemm@1.0 m=1 by flydsl:gemm_m4096:aaaaaaaaaaaa: fallback"
    result = triaged(history, red_run(served=SERVED, expected_ops_errors=[error]), failed)
    assert result["failure"]["kinds"] == ["operator"] and ranked(result) == [(25, 100)]
    assert f"Expected operator: {error}" in result["ticket_md"]


@pytest.mark.parametrize(
    "fingerprint",
    [
        {"hook_errors": [f"e2e: applied 8/9 hooks, without ['{GDN_FORWARD}']"]},
        {
            "weight_update_errors": ["e2e: 9_weight_update_equal"],
            "routes": {GDN_FORWARD: ["fallback:no_workload"]},
        },
    ],
    ids=["named by the error", "a route that fell back"],
)
def test_a_lifecycle_failure_ranks_the_routes_file_then_the_lifecycle_files(history, fingerprint):
    history.merge(30, "aklr/plugins/sglang/hook.py")
    history.merge(31, f"{QWEN}/api.py", "aklr/plugins/sglang/weight_epoch.py")
    failed = history.merge(32, f"{GEMM}/impls/flydsl/gemm_m4096/k.json")
    result = triaged(history, red_run(served=SERVED, **fingerprint), failed)
    assert result["failure"]["kinds"] == ["lifecycle"] and result["verdict"] == "single_suspect"
    assert ranked(result) == [(31, 160), (30, 60), (32, 10)]


def test_commits_with_one_score_are_candidates_the_later_one_first(history):
    history.merge(40, "aklr/plugins/sglang/weight_epoch.py")
    failed = history.merge(41, "aklr/plugins/sglang/hook.py")
    result = triaged(history, red_run(weight_update_errors=["e2e: 9_weight_update_equal"]), failed)
    assert result["verdict"] == "multiple_candidates" and ranked(result) == [(41, 60), (40, 60)]
    assert result["ticket_md"].count("gh workflow run") == 2


def test_a_range_without_a_commit_on_the_rl_path_names_nobody(history):
    failed = history.merge(50, "docs/env.md")
    result = triaged(history, red_run(), failed)
    assert result["verdict"] == "no_suspect_in_range" and result["failure"]["kinds"] == ["unclassified"]
    assert "No commit of the range touches the RL path" in result["ticket_md"]


@pytest.mark.parametrize(
    ("path", "score"),
    [
        ("benchmarks/rl_e2e/recipes/rl_e2e.yaml", 60),
        (".github/workflows/rl-daily-ci.yaml", 60),
        (".github/scripts/safe_gpu_job.py", 60),
        ("benchmarks/rl_e2e/README.md", 0),
        ("benchmarks/e2e_perf/plan.py", 0),
        (".github/workflows/e2e-perf-ci.yaml", 0),
        ("tests/benchmarks/rl_e2e/test_report.py", 0),
    ],
)
def test_a_commit_to_the_runs_own_code_recipe_or_workflow_is_a_suspect(path, score):
    commit = dict.fromkeys(("sha", "pr", "author", "email", "date", "subject")) | {"paths": [path]}
    assert triage.score_commit(commit, [], False)["score"] == score


def test_without_a_green_run_the_range_is_the_day_before_the_failed_commit(history, tmp_path):
    now = 1_800_000_000
    before = history.merge(60, "aklr/plugins/sglang/hook.py", at=now - 30 * 3600)
    suspect = history.merge(61, "aklr/plugins/sglang/weight_epoch.py", at=now - 5 * 3600)
    failed = history.merge(62, "docs/env.md", at=now)
    git = triage.Git(str(history.repo))
    assert git.day_before(failed) == before and git.day_before(history.green) is None
    args = SimpleNamespace(last_green=None, aklr_root=str(history.repo), aklr_sha=failed)
    run_track_b.write_triage(red_run(), args, tmp_path)
    result = json.loads((tmp_path / "triage.json").read_text())
    assert [s["sha"] for s in result["suspects"]] == [suspect]
    assert "24 hours before the failed commit" in (tmp_path / "triage_ticket.md").read_text()


@pytest.mark.parametrize("failed_legs", [["sweep"], ["e2e"]])
def test_the_retest_command_is_a_manual_run_the_daily_workflow_takes(failed_legs):
    # YAML 1.1 reads the bare key `on` as the boolean.
    inputs = yaml.safe_load(DAILY_WORKFLOW.read_text())[True]["workflow_dispatch"]["inputs"]
    command = triage.dispatch_command(failed_legs, "c" * 40)
    given = dict(re.findall(r"-f (\w+)=(\S+)", command))
    assert command.startswith("gh workflow run rl-daily-ci.yaml ") and " --ref main " in command
    assert set(given) <= set(inputs) and given["ref"] == "c" * 40
    assert given["stages"] in inputs["stages"]["options"]
