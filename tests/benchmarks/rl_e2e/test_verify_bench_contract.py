# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gates/verify_bench_contract.py on throwaway repositories: a new point is measured, on this commit, and more than
five percent faster."""

import json
import subprocess
from pathlib import Path

import pytest
from rl_e2e.gates import verify_bench_contract

OLD, NEW = (f"aklr/plugins/aiter/provider/gemm/impls/triton/gemm_n16/{n:016x}.json" for n in (1, 2))


def schema(source: str, *rows: int) -> dict:
    kernel = {"language": "triton", "targets": [], "author": "", "entry_point": "kernel.py::run",
              "sources": [{"path": "kernel.py", "content": source}]}  # fmt: skip
    return {"name": "gemm_n16", "contract_id": "gemm@1.0", "axes": {"m": {"type": "var"}},
            "workloads": [{"axes": {"m": m}} for m in rows], "kernel": kernel}  # fmt: skip


class Change:
    """A repository at a commit that adds a kernel to its base, and the validation run of it."""

    def __init__(self, root: Path) -> None:
        self.root, self.tree = root, {OLD: schema("old", 1), NEW: schema("new", 1)}
        self.git("init", "-q")
        self.base = self.commit(OLD)
        self.tested = self.commit(NEW)
        self.records: list[dict] = []
        self.report = {"head_sha": self.tested, "base_sha": self.base, "bench_paths": [OLD, NEW],
                       "validators": [{"name": "bench", "records": self.records, "skipped_schemas": {}}]}  # fmt: skip
        self.measure(OLD, 1.01, holds=True, threshold="retain")

    def git(self, *args: str) -> str:
        argv = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-C", str(self.root), *args]
        return subprocess.run(argv, check=True, capture_output=True, text=True).stdout.strip()

    def commit(self, path: str) -> str:
        (self.root / path).parent.mkdir(parents=True, exist_ok=True)
        (self.root / path).write_text(json.dumps(self.tree[path]))
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "commit")
        return self.git("rev-parse", "HEAD")

    def measure(self, path: str, ratio: float, **fields) -> None:
        record = {"schema_path": path, "workload": {"axes": {"m": 1}}, "verdict": "passed", "is_demoted": False,
                  "versus": "baseline", "threshold": "hard_entry", "comparison": {"ratio": ratio}, "holds": False,
                  "kernel_hash": verify_bench_contract.kernel_hash(self.tree[path]["kernel"])}  # fmt: skip
        self.records.append(record | fields)

    def verify(self) -> dict:
        repo = verify_bench_contract.GitRepo(self.root)
        return verify_bench_contract.verify(repo, self.report, tested=self.tested, base=self.base, pr_head=self.tested,
                                            under="aklr/plugins/aiter")  # fmt: skip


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
    assert (result["verdict"], result["carried_over"]) == (
        "FAIL" if said else "PASS",
        1,
    )  # the base's point is not new
    assert (said or "") in "\n".join(result["errors"])


def test_a_point_without_a_record_one_not_held_and_a_report_of_another_commit_fail(tmp_path):
    change = Change(tmp_path)
    assert "no record of the point" in change.verify()["errors"][0]
    change.measure(NEW, 1.08)
    assert change.verify()["verdict"] == "PASS"
    change.records[0]["holds"] = False  # the base has the point, and this run does not hold it
    assert "is not above 1.05" in change.verify()["errors"][0]
    change.report["head_sha"] = "d" * 40
    assert "report.json's head_sha is dddd" in change.verify()["errors"][0]
