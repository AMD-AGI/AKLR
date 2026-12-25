# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gates/verify_bench_contract.py on throwaway repositories: a new point is measured, on this commit, and more than
five percent faster."""

import json
from pathlib import Path

import pytest
from rl_e2e.gates import verify_bench_contract

from tests.benchmarks.rl_e2e.git_repo import commit

UNDER = "aklr/plugins/aiter"
OLD, NEW = (f"{UNDER}/provider/gemm/impls/triton/gemm_n16/{n:016x}.json" for n in (1, 2))


def schema(source: str) -> dict:
    sources = [{"path": "kernel.py", "content": source}]
    return {
        "name": "gemm_n16",
        "contract_id": "gemm@1.0",
        "axes": {"m": {"type": "var"}},
        "workloads": [{"axes": {"m": 1}}],
        "kernel": {"language": "triton", "author": "", "entry_point": "kernel.py::run", "sources": sources},
    }


class Change:
    """A repository at a commit that adds a kernel to its base, and the validation run of it."""

    def __init__(self, root: Path) -> None:
        self.root, self.tree = root, {OLD: schema("old"), NEW: schema("new")}
        self.base = commit(root, {OLD: json.dumps(self.tree[OLD])})
        self.tested = self.pr_head = commit(root, {NEW: json.dumps(self.tree[NEW])})
        self.records: list[dict] = []
        bench = {"name": "bench", "records": self.records, "skipped_schemas": {}}
        self.report = {
            "head_sha": self.tested,
            "base_sha": self.base,
            "bench_paths": [OLD, NEW],
            "validators": [bench],
        }
        self.measure(OLD, 1.01, threshold="retain")

    def measure(self, path: str, ratio: float, **fields) -> None:
        record = {
            "schema_path": path,
            "workload": {"axes": {"m": 1}},
            "verdict": "passed",
            "is_demoted": False,
            "versus": "baseline",
            "threshold": "hard_entry",
            "comparison": {"ratio": ratio},
            "kernel_hash": verify_bench_contract.kernel_hash(self.tree[path]["kernel"]),
        }
        self.records.append(record | fields)

    def verify(self) -> dict:
        repo, shas = verify_bench_contract.GitRepo(self.root), {"tested": self.tested, "base": self.base}
        return verify_bench_contract.verify(repo, self.report, **shas, pr_head=self.pr_head, under=UNDER)


@pytest.mark.parametrize(
    ("ratio", "fields", "said"),
    [
        (1.0500001, {}, None),
        (1.05, {}, "is not above 1.05"),
        (1.08, {"verdict": "not_repeatable"}, "verdict 'not_repeatable'"),
        (1.08, {"versus": "unopposed"}, "timed against 'unopposed'"),
        (1.08, {"kernel_hash": "0" * 64}, "another kernel than the commit's"),
    ],
)
def test_a_new_point_is_measured_more_than_five_percent_faster(tmp_path, ratio, fields, said):
    change = Change(tmp_path)
    change.measure(NEW, ratio, **fields)
    result = change.verify()
    assert result["carried_over"] == 1  # the base's point is not new
    assert result["verdict"] == ("FAIL" if said else "PASS")
    assert (said or "") in "\n".join(result["errors"])


def test_a_point_without_a_record_or_not_retained_fails(tmp_path):
    change = Change(tmp_path)
    assert "no record of the point" in change.verify()["errors"][0]
    change.measure(NEW, 1.08)
    change.records[0]["threshold"] = "hard_entry"  # the run measured the base's point as a new one
    assert "ratio 1.0100 is not above 1.05" in change.verify()["errors"][0]


@pytest.mark.parametrize(
    ("field", "said"),
    [
        ("tested", "report.json's head_sha is"),
        ("base", "report.json's base_sha is"),
        ("pr_head", "the pull request's head dddd"),
    ],
)
def test_a_report_of_other_commits_fails(tmp_path, field, said):
    change = Change(tmp_path)
    change.measure(NEW, 1.08)
    setattr(change, field, "d" * 40)
    assert said in change.verify()["errors"][0]
