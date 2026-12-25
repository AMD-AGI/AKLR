#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Does AKLR's validation run prove that each point the pull request adds or edits is more than 5% faster?

`aklr validate` admits a schema at other bars (1.05 itself, 0.99 for a kernel the base serves), and writes a kernel
timed against the one the base serves back as its ratio times that one's stored speedup. Neither is that proof, so
this gate reads the run's own records (report.json). Every new or edited point must be timed against the baseline
or an incumbent, passed, not demoted, and have a ratio strictly above 1.05.

A point is carried over, and not held to that, only where the base (read through git) holds the same kernel at the
same axes and scalars and the run retained it (its record's threshold is `retain`): a run whose contract changed
measures the base's points as new ones. The report must be of the commit and of the base the caller states. `--under`
holds a report of `aklr validate --under DIR` to the points under DIR.

Exit 0 on PASS, 1 on FAIL. Standard library only: ci.yaml's rl-bench-contract runs it on a CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

BENCHMARKS = Path(__file__).resolve().parents[2]
if str(BENCHMARKS) not in sys.path:  # started by its path
    sys.path.insert(0, str(BENCHMARKS))
from utils.files import read_json, write_json

MIN_RATIO = 1.05  # strictly above
OPPONENTS = ("baseline", "incumbent")
SCHEMA_PATH = re.compile(
    r"^aklr/plugins(?:/[^/]+)+/[^/]+/impls/(?P<language>[^/]+)/(?P<name>[^/]+)/(?P<uuid>[0-9a-f]{16})\.json$"
)


class GitRepo:
    """The schema files of an AKLR checkout at a commit."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _git(self, *args: str, stdin: str = "") -> bytes:
        argv = ["git", "-c", f"safe.directory={self.root.resolve()}", "-C", str(self.root), *args]
        return subprocess.run(argv, input=stdin.encode(), stdout=subprocess.PIPE, check=True).stdout

    def is_ancestor(self, ancestor: str, commit: str) -> bool:
        """False too where the checkout does not have one of them."""
        try:
            self._git("merge-base", "--is-ancestor", f"{ancestor}^{{commit}}", f"{commit}^{{commit}}")
        except subprocess.CalledProcessError:
            return False
        return True

    def changed_paths(self, base: str, tested: str) -> list[str]:
        """The files that differ, a rename as a deletion and an addition."""
        return (
            self._git("diff", "--name-only", "--no-renames", base, tested, "--", "aklr/plugins")
            .decode()
            .splitlines()
        )

    def paths_at(self, sha: str, directory: str) -> list[str]:
        return self._git("ls-tree", "-r", "--name-only", sha, "--", directory).decode().splitlines()

    def texts_at(self, sha: str, paths: list[str]) -> dict[str, str]:
        """The texts of those of the files the commit holds."""
        out = self._git("cat-file", "--batch", stdin="".join(f"{sha}:{path}\n" for path in paths))
        at, texts = 0, {}
        for path in paths:
            end = out.index(b"\n", at)
            header, at = out[at:end], end + 1
            if not header.endswith(b" missing"):
                size = int(header.rsplit(b" ", 1)[1])
                texts[path] = out[at : at + size].decode()
                at += size + 1
        return texts


def kernel_hash(kernel: dict) -> str:
    """AKLR's `kernel.content_hash`: the entry point and the sources alone make the kernel."""
    parts = {
        "entry_point": kernel["entry_point"],
        "sources": [[s["path"], s["content"]] for s in kernel["sources"]],
    }
    text = json.dumps(parts, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def workload_key(axes: dict) -> str:
    return ",".join(f"{axis}={value}" for axis, value in axes.items())


def parse_schema(text: str) -> dict | None:
    """None for a definition, a schema without a kernel."""
    schema = json.loads(text)
    return schema if (schema.get("kernel") or {}).get("sources") else None


def impls_directory(path: str) -> str:
    return path.rsplit("/", 3)[0]


def base_workloads(repo: GitRepo, base: str, path: str, kernel: dict) -> list[dict]:
    """The workloads the base holds of a schema's kernel. As validation does: among the schemas of its name under
    the same impls/, in any language, and a kernel that differs in more than `author` is another one."""
    name = SCHEMA_PATH.fullmatch(path)["name"]
    paths = [
        other
        for other in repo.paths_at(base, impls_directory(path))
        if (found := SCHEMA_PATH.fullmatch(other)) and found["name"] == name
    ]
    schemas = [parse_schema(text) for text in repo.texts_at(base, paths).values()]
    return [
        workload
        for schema in schemas
        if schema and {**schema["kernel"], "author": ""} == {**kernel, "author": ""}
        for workload in schema["workloads"]
    ]


def failures_of(record: dict, kernel: str) -> list[str]:
    """Why a record does not prove its point more than 5% faster."""
    failures = []
    if record["kernel_hash"] != kernel:
        failures.append("measured another kernel than the commit's")
    if record["versus"] not in OPPONENTS:
        failures.append(f"timed against {record['versus']!r}, not the baseline or an incumbent")
    if record["verdict"] != "passed":
        failures.append(f"verdict {record['verdict']!r}")
    if record["is_demoted"]:
        failures.append("demoted")
    if record["comparison"] is None:
        failures.append("no comparison: the point was not timed")
    elif not record["comparison"]["ratio"] > MIN_RATIO:
        failures.append(f"ratio {record['comparison']['ratio']:.4f} is not above {MIN_RATIO}")
    return failures


def judge_points(
    repo: GitRepo, report: dict, *, tested: str, base: str, under: str
) -> tuple[list[dict], int]:
    """The points the change adds or edits, each with its failures, and how many others were carried over."""
    bench = next((v for v in report["validators"] if v["name"] == "bench"), {})
    records = {(r["schema_path"], workload_key(r["workload"]["axes"])): r for r in bench.get("records", ())}
    if len(records) != len(bench.get("records", ())):
        raise ValueError("report.json has two records of one point: which one stands is not known")
    skipped = bench.get("skipped_schemas", {})
    changed = [
        path
        for path in repo.changed_paths(base, tested)
        if SCHEMA_PATH.fullmatch(path) and path.startswith(under.rstrip("/") + "/")
    ]
    paths = sorted({*changed, *report["bench_paths"]})
    in_base = repo.texts_at(base, paths)
    points, carried_over = [], 0
    for path, text in repo.texts_at(tested, paths).items():
        if (schema := parse_schema(text)) is None:
            continue
        kernel = kernel_hash(schema["kernel"])
        held = base_workloads(repo, base, path, schema["kernel"])
        for workload in schema["workloads"]:
            key = workload_key(workload["axes"])
            record = records.get((path, key))
            is_in_base = any(
                w["axes"] == workload["axes"] and w.get("scalars", {}) == workload.get("scalars", {})
                for w in held
            )
            # validation benches no file of the base that was edited around its kernel and workloads
            has_no_bench = record is None and path in in_base and path not in report["bench_paths"]
            if is_in_base and (has_no_bench or (record is not None and record["threshold"] == "retain")):
                carried_over += 1
                continue
            if record is not None:
                failures = failures_of(record, kernel)
            elif path in skipped:
                failures = [f"the bench skipped its schema: {skipped[path]}"]
            else:
                failures = ["report.json has no record of the point"]
            point = {"schema_path": path, "workload_key": key, "failures": failures}
            if record is not None:
                point |= {name: record[name] for name in ("versus", "threshold", "verdict", "comparison")}
            points.append(point)
    return points, carried_over


def verify(repo: GitRepo, report: dict | None, *, tested: str, base: str, pr_head: str, under: str) -> dict:
    errors, points, carried_over = [], [], 0
    if report is None:
        errors.append("no report.json: the test job ended before its validation did")
    else:
        for field, expected in (("head_sha", tested), ("base_sha", base)):
            if report[field] != expected:
                errors.append(f"report.json's {field} is {report[field]}, this run's is {expected}")
    for name, commit in (("base", base), ("pull request's head", pr_head)):
        if not repo.is_ancestor(commit, tested):
            errors.append(f"the {name} {commit} is not a commit {tested} descends from in this checkout")
    if not errors:
        points, carried_over = judge_points(repo, report, tested=tested, base=base, under=under)
        errors = [f"{p['schema_path']} {p['workload_key']}: {f}" for p in points for f in p["failures"]]
    return {
        "gate": "verify_bench_contract",
        "verdict": "FAIL" if errors else "PASS",
        "under": under,
        "shas": {"pr_head_sha": pr_head, "tested_sha": tested, "base_sha": base},
        "min_ratio": MIN_RATIO,
        "errors": errors,
        "points": points,
        "carried_over": carried_over,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--repo", required=True, help="the AKLR checkout, with the base and the commit tested"
    )
    parser.add_argument(
        "--report", required=True, type=Path, help="the directory `aklr validate --out` wrote"
    )
    parser.add_argument("--under", required=True, metavar="DIR", help="what the run validated")
    parser.add_argument("--expect-tested", required=True, metavar="SHA")
    parser.add_argument("--expect-base", required=True, metavar="SHA")
    parser.add_argument(
        "--pr-head", required=True, metavar="SHA", help="the commit tested is its merge commit"
    )
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args(argv)
    report = args.report / "report.json"
    result = verify(
        GitRepo(args.repo),
        read_json(report) if report.is_file() else None,
        tested=args.expect_tested,
        base=args.expect_base,
        pr_head=args.pr_head,
        under=args.under,
    )
    write_json(args.out_json, result)
    print(
        f"verify_bench_contract: {result['verdict']} ({len(result['points'])} new or edited points, "
        f"{result['carried_over']} carried over)"
    )
    for error in result["errors"]:
        print(f"  FAIL {error}")
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
