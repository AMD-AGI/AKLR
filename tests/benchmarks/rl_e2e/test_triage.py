# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""triage.py on a throwaway repository: whom a red run's ticket names."""

import subprocess

from rl_e2e import triage

GEMM = "aklr/plugins/aiter/provider/gemm"


def test_a_red_line_names_the_commit_that_changed_the_served_kernel_and_not_one_that_did_not_run(tmp_path):
    def git(*args: str) -> str:
        argv = ["git", "-C", str(tmp_path), "-c", "user.name=a", "-c", "user.email=a@example.test", *args]
        return subprocess.run(argv, check=True, capture_output=True, text=True).stdout.strip()

    def merge(number: int, path: str) -> str:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(f'{{"contract_id": "gemm@1.0", "change": {number}}}\n')
        git("add", "-A")
        git("commit", "-q", "-m", f"change (#{number})")
        return git("rev-parse", "HEAD")

    git("init", "-q")
    green = merge(1, f"{GEMM}/impls/flydsl/gemm_m4096/k.json")
    merge(2, "docs/env.md")
    merge(3, f"{GEMM}/impls/flydsl/gemm_n64/k.json")
    culprit = merge(4, f"{GEMM}/impls/flydsl/gemm_m4096/k.json")
    lists = (
        "failed_checks",
        "hook_errors",
        "provider_errors",
        "weight_update_errors",
        "expected_ops_errors",
        "fallback",
    )
    fingerprint = dict.fromkeys(lists, []) | {
        "failed_legs": ["e2e"], "routes": {},
        "served": [{"contract": "gemm@1.0", "kernel_refs": ["flydsl:gemm_m4096:aaaaaaaaaaaa"]}],
        "metrics_out_of_line": [{"leg": "e2e", "metric": "train_rollout_kl", "limit": {}, "by_step": {"on": 0.0004}}],
    }  # fmt: skip
    red = {
        "track": "B",
        "verdict": "FAIL",
        "aiter_mode": "stack",
        "node": "mi355x",
        "fingerprint": fingerprint,
    }
    repo = triage.Git(str(tmp_path))
    result = triage.triage(red, repo.commits(green, culprit), git=repo, last_green=green, failed=culprit)
    assert [suspect["pr"] for suspect in result["suspects"]] == [4]
    assert f"-f ref={culprit}" in result["ticket_md"]
