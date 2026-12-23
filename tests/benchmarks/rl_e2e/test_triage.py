# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""triage.py on a throwaway repository: whom a red run's ticket names."""

from rl_e2e import triage

from tests.benchmarks.rl_e2e.git_repo import commit

GEMM = "aklr/plugins/aiter/provider/gemm"


def test_a_red_line_names_the_commit_that_changed_the_served_kernel_and_not_one_that_did_not_run(tmp_path):
    def change(number: int, path: str) -> str:
        files = {path: f'{{"contract_id": "gemm@1.0", "change": {number}}}\n'}
        return commit(tmp_path, files, f"change (#{number})")

    green = change(1, f"{GEMM}/impls/flydsl/gemm_m4096/k.json")
    change(2, "docs/env.md")
    change(3, f"{GEMM}/impls/flydsl/gemm_n64/k.json")
    culprit = change(4, f"{GEMM}/impls/flydsl/gemm_m4096/k.json")
    slower = {"pass": False, "off": 1280.0, "on": 1200.0, "limits": {"delta_pct_min": -3.0}}
    pair = {"failed_checks": ["e2e_no_regression"], "checks": {"e2e_no_regression": slower}}
    stages = {
        "sweep": {"state": "PASS", "verdict": {"problems": [], "points": {}}},
        "e2e": {"state": "FAIL", "verdict": pair},
    }
    served = {"contract": "gemm@1.0", "served_points": 4, "fallback_points": 0, "reasons": []}
    contracts = [served | {"kernels": ["flydsl:gemm_m4096:aaaaaaaaaaaa"]}]
    failure = triage.failure_of(stages, {"state": "SERVED", "problems": []}, contracts)
    ticket = triage.triage(failure, str(tmp_path), last_green=green, failed=culprit)
    assert "One suspect: PR #4 by t" in ticket
    assert "change (#3)" in ticket.partition("Set aside:")[2]
    assert "Out of line: `e2e_no_regression`" in ticket
    assert f"-f ref={culprit}" in ticket
