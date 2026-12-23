#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""L1a -> L1b/L2: does AKLR's validation run prove that what this change adds or edits is more than 5% faster?

AKLR's `python -m aklr validate` judges a kernel's schema, and three of its numbers are easy to take for that proof
and are not:

- a schema's stored `speedup` is over the baseline. A new kernel timed against the kernel the base serves (its
  "incumbent") is written back as its ratio times the incumbent's stored speedup: 1.04 over an incumbent stored at
  1.20 is written as 1.248, `accuracy: passed`, and the record says `not_faster`;
- a schema is admitted when one workload reaches the bar, at `>=`: exactly 1.050 is admitted, and a kernel the base
  already holds is admitted again at 1.03 (`bench.soft_admissions`);
- a record's `threshold` is `retain` (0.99) for a point of a kernel the base holds, and so it is for the same kernel
  at the same point with other scalars (an RMSNorm at another epsilon), and for every point of a run without `--base`.

So this gate reads the records (`report.json`, `bench.records`) and holds each point the change adds or edits to
its own rule, whatever its threshold was: timed against the baseline or an incumbent, `verdict == "passed"`, not
demoted, and `comparison.ratio > 1.05`, strictly. Which points those are it derives itself, from the schema files at
the base and at the commit measured: a point is carried over only when the base holds the same kernel (its entry
point and sources) at the same workload key with the same scalars. `report.json` is all it needs of the run: the
commit measured and its base (`head_sha`, `base_sha`), the schemas benched (`bench_paths`), and per record the plan
that explains its threshold and admission (`is_released`, `defends`, `holds`, `admission`) and the axes its
contract leaves any size (`any_size_axes`). Every record that carries a plan is held to it, a carried-over point's
too. The pull request's head is the commit measured unless the caller states another (`--pr-head`, where validate
ran on the pull request's merge commit): the commit measured must then descend from it.

A point's artifact is in one of these states:

    MEASURED               measured; validate's schemas/ was not given, so whether it moved is not said
    MEASURED_UPDATED       measured, and validate's own schemas/ holds the file, with the report's measurement
    MEASURED_UNCHANGED     measured, and validate did not write the file back: no workload of the schema moved
                           (accuracy as committed, speedup within 2% of it). Not a missing file.
    SKIPPED / NOT_MEASURED the bench skipped the schema, could not measure it, or measured it and no schema file
                           can hold the measurement (a kernel of several targets); fails a point this gate must check
    MISSING / MISMATCHED   no record, two records that differ, one that is not of this commit, base or kernel, or a
                           schemas/ without a file validate writes back; fails

validate's `schemas/` (the directory AKLR itself reads as `AKLR_MEASURED_DIR`) is optional (`--schemas`, default
`<report>/schemas` where it is there). Given, it is held to the report: a file of it must hold the kernel and the
measurement `report.json` states, and a schema the run moved (by AKLR's own rule of what it writes back: a
workload's accuracy or the presence of its speedup changed, or its speedup moved by more than 2% of what is
committed) must have its file there. A stage that serves from another directory than `<report>/schemas` names it
here, so that what it serves is what was proven.

A point is carried over, and proves nothing of the change, only where the diff and the run's record both say the
base holds it; where they disagree, or the run says nothing of a schema it benched or the change added, it is
judged as new. What the gate hands on to gates/verify_target_served.py (`--out-targets`) names each point as the
commit's own schema file names it (its name is the scenario, its axes the point, `language:name:hash` the kernel).
A schema file's axes are not exactly a trace's: it also states sizes derived from others, and leaves out an axis
its contract fills with a default, so the next gate compares the axes both name (gates/targets_contract.py,
`same_point`). Which axes a trace may carry at any size the contract says and no schema file does: validate
writes them into each record, and they are handed on as the record states them: the records of one contract
must all state the same, and an axis so named that the commit's schema states must vary there.

AKLR's CI validates in three jobs, each the schemas under one directory (`aklr validate --under`): `--under DIR`
holds a job's report to the points under its own directory, and leaves a schema the change touches elsewhere to
the job that measured it.

A change with no schema to measure (routes, the weight epoch) has no validation run: `--has-bench-paths false`
passes with `measurement_artifact: "not_required (has_bench_paths=false)"`, unless the change does touch a kernel's
schema, which then was skipped.

Standard library only; `--repo` is the AKLR checkout, read through git.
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
if str(BENCHMARKS) not in sys.path:  # started by its path, as in a pod: benchmarks/ holds the packages
    sys.path.insert(0, str(BENCHMARKS))
from rl_e2e.gates import targets_contract
from rl_e2e.gates.gate_common import write_json

# the gate's own bar: strictly above, whatever bars the validation run was configured with
MIN_RATIO = 1.05
# what dispatch must serve at in the stage that serves what this run measured
MIN_SPEEDUP = 1.05
OPPONENTS = ("baseline", "incumbent")
SCHEMA_PATH = re.compile(
    r"^aklr/plugins(?:/[^/]+)+/[^/]+/impls/(?P<language>[^/]+)/(?P<name>[^/]+)/(?P<uuid>[0-9a-f]{16})\.json$"
)
NOT_REQUIRED = "not_required (has_bench_paths=false)"
MEASURED = ("MEASURED", "MEASURED_UPDATED", "MEASURED_UNCHANGED")
NOT_MEASURED = "SKIPPED / NOT_MEASURED"
MISSING = "MISSING / MISMATCHED"
# AKLR's _REWRITE_TOLERANCE: validate writes a schema back when a speedup moved by more than this
REWRITE_TOLERANCE = 0.02


class GitRepo:
    """The schema files of an AKLR checkout at a commit."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _git(self, *args: str) -> subprocess.CompletedProcess:
        argv = ["git", "-c", f"safe.directory={self.root.resolve()}", "-C", str(self.root), *args]
        return subprocess.run(argv, capture_output=True, text=True, check=False)

    def is_ancestor(self, base: str, tested: str) -> bool:
        """Whether base is a commit this checkout has and tested descends from."""
        return (
            self._git("merge-base", "--is-ancestor", f"{base}^{{commit}}", f"{tested}^{{commit}}").returncode
            == 0
        )

    def changed_paths(self, base: str, tested: str) -> list[str]:
        """The files that differ between the two commits, a rename as a deletion and an addition."""
        done = self._git("diff", "--name-only", "--no-renames", base, tested, "--", "aklr/plugins")
        if done.returncode:
            raise ValueError(f"git diff {base[:12]} {tested[:12]} failed: {done.stderr.strip()}")
        return sorted(line for line in done.stdout.splitlines() if line)

    def paths_at(self, sha: str, directory: str) -> list[str]:
        done = self._git("ls-tree", "-r", "--name-only", sha, "--", directory)
        if done.returncode:
            raise ValueError(f"git ls-tree {sha[:12]} {directory} failed: {done.stderr.strip()}")
        return sorted(line for line in done.stdout.splitlines() if line)

    def is_commit(self, sha: str) -> bool:
        return self._git("cat-file", "-e", f"{sha}^{{commit}}").returncode == 0

    def texts_at(self, sha: str, paths: list[str]) -> dict[str, str]:
        """The texts of files a commit holds, read in one `git cat-file --batch`: for a directory's schemas, one
        process instead of one per file."""
        if not paths:
            return {}
        argv = [
            "git",
            "-c",
            f"safe.directory={self.root.resolve()}",
            "-C",
            str(self.root),
            "cat-file",
            "--batch",
        ]
        request = "".join(f"{sha}:{path}\n" for path in paths).encode()
        done = subprocess.run(argv, input=request, capture_output=True, check=False)
        if done.returncode:
            raise ValueError(
                f"git cat-file --batch at {sha[:12]} failed: {done.stderr.decode(errors='replace').strip()}"
            )
        out, at, texts = done.stdout, 0, {}
        for path in paths:
            end = out.index(b"\n", at)
            header = out[at:end].decode()
            if header.endswith(" missing"):
                raise ValueError(f"git cat-file: {sha[:12]}:{path} is missing")
            size = int(header.rsplit(" ", 1)[1])
            texts[path] = out[end + 1 : end + 1 + size].decode()
            at = end + 1 + size + 1
        return texts

    def text_at(self, sha: str, path: str) -> str | None:
        """A file's text at a commit; None only when the commit holds no such file. A git that cannot answer
        (another repository, a commit or a blob it does not have) raises: it is not a deleted file."""
        done = self._git("show", f"{sha}:{path}")
        if done.returncode == 0:
            return done.stdout
        listed = self._git("ls-tree", "--name-only", sha, "--", path)
        if listed.returncode or listed.stdout.strip():
            raise ValueError(f"git show {sha[:12]}:{path} failed: {(done.stderr or listed.stderr).strip()}")
        return None


def kernel_hash(kernel: dict) -> str:
    """AKLR's `kernel.content_hash`: sha256 of the entry point and the sources, so that `targets`, `requires` and
    `author` do not make another kernel."""
    parts = {
        "entry_point": kernel["entry_point"],
        "sources": [[s["path"], s["content"]] for s in kernel["sources"]],
    }
    text = json.dumps(parts, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def workload_key(axes: dict) -> str:
    """A workload's key as the records write it: `m=1,n=32`."""
    return ",".join(f"{axis}={value}" for axis, value in axes.items())


def parse_schema(text: str | None) -> dict | None:
    """A schema file's json when it holds a kernel; None for a definition (no sources) or what does not parse."""
    try:
        schema = json.loads(text) if text else None
    except ValueError:
        return None
    if not isinstance(schema, dict) or not (schema.get("kernel") or {}).get("sources"):
        return None
    return schema


class SchemaIndex:
    """The kernel schemas of an op's impls/ directory at a commit, read once per (commit, directory) however many
    workloads ask: a directory holds hundreds of schemas, and each schema tens of workloads."""

    def __init__(self, repo) -> None:
        self.repo = repo
        self._schemas: dict[tuple[str, str], dict[str, dict]] = {}
        self._refs: dict[tuple[str, str], dict[str, list[str]]] = {}

    def schemas(self, sha: str, directory: str) -> dict[str, dict]:
        """{path: schema} of the commit's kernel schemas under `directory`."""
        if (sha, directory) not in self._schemas:
            paths = [p for p in self.repo.paths_at(sha, directory) if SCHEMA_PATH.fullmatch(p)]
            texts = self.repo.texts_at(sha, paths)
            parsed = {path: parse_schema(texts[path]) for path in paths}
            self._schemas[(sha, directory)] = {
                path: schema for path, schema in parsed.items() if schema is not None
            }
        return self._schemas[(sha, directory)]

    def kernel_refs(self, sha: str, directory: str) -> dict[str, list[str]]:
        """{kernel hash: every `language:schema name:hash prefix` it is held under in the directory}."""
        if (sha, directory) not in self._refs:
            refs: dict[str, list[str]] = {}
            for schema in self.schemas(sha, directory).values():
                content = kernel_hash(schema["kernel"])
                ref = f"{schema['kernel'].get('language')}:{schema.get('name')}:{content[:12]}"
                if ref not in refs.setdefault(content, []):
                    refs[content].append(ref)
            self._refs[(sha, directory)] = refs
        return self._refs[(sha, directory)]


def impls_directory(path: str) -> str:
    return path.rsplit("/", 3)[0]


def base_kernels(index: SchemaIndex, base_sha: str, path: str) -> list[dict]:
    """The base's schemas a head schema is compared with, as AKLR's incumbent pool reads them: those of its name
    under the same impls/ directory, in any language."""
    name = SCHEMA_PATH.fullmatch(path)["name"]
    return [
        schema
        for base_path, schema in index.schemas(base_sha, impls_directory(path)).items()
        if SCHEMA_PATH.fullmatch(base_path)["name"] == name
    ]


def same_kernel(one: dict, other: dict) -> bool:
    """AKLR's `KernelSpec.same_kernel`: equal but perhaps for `author`. Another language, other targets or other
    requirements make another kernel to validation, which plans it as new, though the sources are the same."""
    return {**one, "author": ""} == {**other, "author": ""}


def classify(schema: dict, held: list[dict]) -> list[dict]:
    """Each workload of a head schema against the base's: `unchanged` when the base holds this kernel at this key
    with these scalars, else what is new: the scalars, the point, or the kernel."""
    own = kernel_hash(schema["kernel"])
    same_kernel_workloads = [
        w for base in held if same_kernel(base["kernel"], schema["kernel"]) for w in base.get("workloads", ())
    ]
    points = []
    for workload in schema.get("workloads", ()):
        key, scalars = workload_key(workload["axes"]), workload.get("scalars", {})
        at_key = [w for w in same_kernel_workloads if workload_key(w["axes"]) == key]
        if any(w.get("scalars", {}) == scalars for w in at_key):
            change = "unchanged"
        elif at_key:
            change = "scalars_changed"
        elif same_kernel_workloads:
            change = "new_point"
        else:
            change = "new_kernel"
        points.append({"workload_key": key, "scalars": scalars, "kernel_hash": own, "change": change})
    return points


def derive_targets(
    repo,
    base_sha: str | None,
    tested_sha: str,
    bench_paths: list[str],
    index: SchemaIndex | None = None,
    under: str | None = None,
) -> list[dict]:
    """Every point of the schemas the run benched and of the kernel schemas the change touches, each with what
    changed in it. Without a base, every point is taken as new (`no_base`). `under`: the run validated the schemas
    under this directory alone (`aklr validate --under`), and a schema the change touches elsewhere is another
    run's to prove."""
    index = index or SchemaIndex(repo)
    paths = set(bench_paths)
    if base_sha is not None:
        prefix = None if under is None else under.rstrip("/") + "/"
        paths |= {
            p
            for p in repo.changed_paths(base_sha, tested_sha)
            if SCHEMA_PATH.fullmatch(p) and (prefix is None or p.startswith(prefix))
        }
    targets = []
    for path in sorted(paths):
        text = repo.text_at(tested_sha, path)
        if text is None and path in bench_paths:
            raise ValueError(f"the run benched {path}, which the commit {tested_sha[:12]} does not hold")
        schema = parse_schema(text)
        if schema is None:  # deleted by the change, or a definition without a kernel: nothing to serve
            continue
        held = [] if base_sha is None else base_kernels(index, base_sha, path)
        is_added = base_sha is None or repo.text_at(base_sha, path) is None
        for point, workload in zip(classify(schema, held), schema["workloads"], strict=True):
            if base_sha is None:
                point["change"] = "no_base"
            targets.append(
                {
                    "schema_path": path,
                    "contract_id": schema.get("contract_id"),
                    "is_added": is_added,
                    "is_benched": path in bench_paths,
                    "committed_workloads": schema["workloads"],
                    **point,
                    **schema_identity(schema, workload),
                }
            )
    return targets


def schema_identity(schema: dict, workload: dict) -> dict:
    """What a schema file itself says of how dispatch traces one of its workloads: the scenario is the schema's
    name, each axis is the workload's value where the axis varies and the schema's where it is constant, and the
    kernel is `language:schema name:hash prefix`. `point` is the schema's axes as text: every axis a trace carries
    and the schema states has this value in the trace, and a trace carries each axis that varies here."""
    axes = {
        name: workload["axes"].get(name) if axis.get("type") == "var" else axis.get("value")
        for name, axis in (schema.get("axes") or {}).items()
    }
    return {
        "scenario": schema.get("name"),
        "schema_axes": {name: str(value) for name, value in axes.items()},
        "point": ",".join(f"{name}={value}" for name, value in axes.items()),
        "var_axes": [name for name, axis in (schema.get("axes") or {}).items() if axis.get("type") == "var"],
        "kernel_targets": list(schema["kernel"].get("targets") or ()),
        "kernel_ref": f"{schema['kernel'].get('language')}:{schema.get('name')}:{kernel_hash(schema['kernel'])[:12]}",
    }


def kernel_refs(index: SchemaIndex, tested_sha: str, target: dict) -> list[str]:
    """Every name dispatch may trace the target's kernel under: a kernel is built once and named after the first
    schema it was built for, so each schema of the op that holds these sources lends its name. Its own first."""
    held = index.kernel_refs(tested_sha, impls_directory(target["schema_path"])).get(
        target["kernel_hash"], []
    )
    return [target["kernel_ref"], *(ref for ref in held if ref != target["kernel_ref"])]


def committed_targets(aklr_root: str, schema_paths: list[str], limit: int | None = None) -> list[dict]:
    """The workloads of schema files a checkout commits, as targets: what each file itself says of how dispatch
    traces its workloads (a change's are read the same way, from git). `any_size_axes` is left empty here: the
    contract says them, and the caller fills them in."""
    root, targets = Path(aklr_root), []
    for path in schema_paths:
        schema = parse_schema((root / path).read_text())
        if schema is None:
            raise ValueError(f"{path} holds no kernel: a definition, or not a schema")
        own = kernel_hash(schema["kernel"])
        # a kernel is built once and traced under the first schema's name it was built for
        refs: list[str] = []
        for other in sorted((root / impls_directory(path)).glob("*/*/*.json")):
            held = parse_schema(other.read_text())
            if held is not None and kernel_hash(held["kernel"]) == own:
                ref = f"{held['kernel'].get('language')}:{held.get('name')}:{own[:12]}"
                if ref not in refs:
                    refs.append(ref)
        for workload in schema["workloads"][:limit]:
            identity = schema_identity(schema, workload)
            targets.append({
                "schema_path": path,
                "workload_key": workload_key(workload["axes"]),
                "contract_id": schema.get("contract_id"),
                "scenario": identity["scenario"],
                "point": identity["point"],
                "any_size_axes": [],
                "kernel_refs": [identity["kernel_ref"], *(r for r in refs if r != identity["kernel_ref"])],
                "kernel_hash": own,
            })  # fmt: skip
    return targets


PLAN_FIELDS = ("is_released", "defends", "holds", "versus", "threshold", "admission")
PLAN_VALUES = {
    "is_released": (True, False),
    "defends": (True, False),
    "holds": (True, False),
    "versus": OPPONENTS,
    "threshold": ("hard_entry", "retain"),
    "admission": ("hard_entry", "soft_entry"),
}


def plan_problems(record: dict, *, is_pull_request: bool, is_changed: bool) -> list[str]:
    """Where a record's plan is not one AKLR's SchemaPlan writes: a field missing (a report of an AKLR that did not
    record it, or a point not timed against an opponent), a value that is none of the field's, or a threshold and
    admission that do not follow from (is_released, defends, holds, versus). A carried-over point's record is held
    to this as a new point's is."""
    absent = [name for name in PLAN_FIELDS if record.get(name) is None]
    if absent:
        return [f"the record carries no plan ({', '.join(absent)}): validate again with this AKLR"]
    # `is` for the flags: 1 and 0 are not AKLR's booleans
    wrong = [
        f"{name}={record[name]!r}"
        for name, allowed in PLAN_VALUES.items()
        if not any(
            record[name] is value or (isinstance(value, str) and record[name] == value) for value in allowed
        )
    ]
    if wrong:
        return [f"the record's plan is not one validate writes ({', '.join(wrong)})"]
    problems = []
    threshold, admission = expected_plan(record)
    if (record["threshold"], record["admission"]) != (threshold, admission):
        problems.append(
            f"the run planned ({record['threshold']}, {record['admission']}), "
            f"its (is_released, defends, holds, versus) give ({threshold}, {admission})"
        )
    if is_pull_request and is_changed and record["holds"]:
        problems.append("the run says the base holds this point as it is; the diff says it changed")
    return problems


def any_size_problems(target: dict, record: dict) -> list[str]:
    """Which axes a trace may carry at any size is the contract's, which no schema file states: the run's record
    (validate's) says it, as a list of axis names (a record without it is an earlier AKLR's). An axis so named
    that the commit's schema states must vary there: one the schema fixes is compared like any other. One the
    schema leaves out (the contract fills it with a default) is not the schema's to say."""
    free = record.get("any_size_axes")
    if not isinstance(free, list) or not all(isinstance(axis, str) for axis in free):
        return [f"the record's any_size_axes {free!r} are not a list of axes: validate again with this AKLR"]
    fixed = [axis for axis in free if axis in target["schema_axes"] and axis not in target["var_axes"]]
    if fixed:
        return [f"the record's any_size_axes {free!r} name {fixed}, which the commit's schema fixes"]
    return []


def any_size_disagreements(targets: list[dict], records: dict) -> list[str]:
    """AKLR reads a contract's any-size axes once, from the contract: records of one contract that state them
    differently are not one run's, and the wider list would let one workload's trace stand in for another's."""
    stated: dict[str, set] = {}
    for target in targets:
        record = records.get((target["schema_path"], target["workload_key"]))
        free = None if record is None else record.get("any_size_axes")
        if isinstance(free, list) and all(isinstance(axis, str) for axis in free):
            stated.setdefault(target["contract_id"], set()).add(tuple(free))
    return [
        f"the records of {contract} disagree on its any_size_axes: {sorted(map(list, lists))}"
        for contract, lists in sorted(stated.items(), key=lambda item: str(item[0]))
        if len(lists) > 1
    ]


def is_written_back(committed: list[dict], measured: dict) -> bool:
    """AKLR's ValidationReport.measured_schemas: validate writes a schema's file into schemas/ when the run moved
    a workload of it: its accuracy, whether it has a speedup or a time, or its speedup by more than 2% of the
    committed one. A workload the report holds no measurement of counts as moved."""

    def state(workload: dict) -> tuple:
        return workload.get("accuracy"), workload.get("speedup") is None, workload.get("microseconds") is None

    for workload in committed:
        result = measured.get(workload_key(workload["axes"]))
        if result is None or state(workload) != state(result):
            return True
        if (
            result.get("speedup") is not None
            and abs(result["speedup"] / workload["speedup"] - 1) > REWRITE_TOLERANCE
        ):
            return True
    return False


def any_size_axes(target: dict, record: dict) -> list[str]:
    """The any-size axes handed on with a target: the record's (the contract's) that the commit's schema states.
    One the schema leaves out is in no target's point, and a trace's value of it is not compared."""
    free = record.get("any_size_axes")
    return [axis for axis in free if axis in target["schema_axes"]] if isinstance(free, list) else []


def expected_plan(point: dict) -> tuple[str, str]:
    """(threshold, admission) as AKLR's SchemaPlan decides them: Hard Entry against an incumbent, and for a kernel
    new to a released base; Retain for a point of a kernel the base holds and for every point without a released
    base. Admission is Soft Entry only where the base holds the kernel at this point with these scalars."""
    hard = point["versus"] == "incumbent" or (point["is_released"] and not point["defends"])
    return ("hard_entry" if hard else "retain"), ("soft_entry" if point["holds"] else "hard_entry")


def faster_failures(record: dict) -> list[str]:
    """Why a record does not prove its point more than 5% faster; empty when it does."""
    failures = []
    comparison = record.get("comparison")
    if comparison is None:
        failures.append("no comparison: the point was not timed")
    if record.get("versus") not in OPPONENTS:
        failures.append(f"timed against {record.get('versus')!r}, not the baseline or an incumbent")
    if record.get("verdict") != "passed":
        failures.append(f"verdict {record.get('verdict')!r}")
    if record.get("is_demoted") is not False:
        failures.append("demoted")
    if comparison is not None and not comparison["ratio"] > MIN_RATIO:
        failures.append(f"ratio {comparison['ratio']:.4f} is not above {MIN_RATIO}")
    return failures


# what a target carries for this gate's own checks and is not part of a point's result
HELD_BACK = ("schema_axes", "var_axes", "kernel_targets", "committed_workloads")


def _read_json(path: Path | None) -> dict | None:
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text())


def _bench(report: dict | None) -> dict:
    validators = (report or {}).get("validators", ())
    return next((v for v in validators if v.get("name") == "bench"), None) or {}


def _artifact(target: dict, record: dict | None, report: dict, bench: dict, schemas: Path | None) -> tuple:
    """A target point's artifact state and what is wrong with it."""
    path, key = target["schema_path"], target["workload_key"]
    if record is None:
        if path in bench.get("skipped_schemas", {}):
            return NOT_MEASURED, [f"the bench skipped its schema: {bench['skipped_schemas'][path]}"]
        return MISSING, ["report.json has no record of the point"]
    measured = bench.get("evaluations", {}).get(path)
    evaluation = (measured or {}).get(key)
    problems = []
    if record.get("kernel_hash") != target["kernel_hash"]:
        problems.append("measured another kernel than the commit's")
    if evaluation is not None and evaluation.get("scalars", {}) != target["scalars"]:
        problems.append("measured at other scalars than the commit's")
    if problems:
        return MISSING, problems
    if record.get("comparison") is None:
        return NOT_MEASURED, [f"the bench did not time it (verdict {record.get('verdict')!r})"]
    if evaluation is None:
        return NOT_MEASURED, ["the run holds no measurement of its schema: a workload of it was not measured"]
    platform = report.get("platform") or {}
    device = {name: platform[name] for name in ("arch", "hardware") if name in platform}
    kernel_targets = target["kernel_targets"]
    if len(kernel_targets) != 1 or any(
        kernel_targets[0].get(name) != value for name, value in device.items()
    ):
        # validate writes back, and dispatch reads, only a schema of one target, the device measured
        return NOT_MEASURED, [
            "measured, and its schema cannot hold the measurement: no stage serves it as measured"
        ]
    if schemas is None:
        return "MEASURED", []
    file = schemas / path
    if not file.is_file():
        if is_written_back(target["committed_workloads"], measured):
            return MISSING, [
                "validate's schemas/ has no file of its schema, which the run moved and writes back"
            ]
        return "MEASURED_UNCHANGED", []
    schema = parse_schema(file.read_text())
    written = {workload_key(w["axes"]): w for w in (schema or {}).get("workloads", ())}.get(key)
    if schema is None or kernel_hash(schema["kernel"]) != target["kernel_hash"]:
        problems.append("validate's schemas/ holds another kernel in its file")
    elif written is None or any(written.get(f) != evaluation.get(f) for f in ("accuracy", "speedup")):
        problems.append("validate's schemas/ holds another measurement than report.json")
    elif written.get("scalars", {}) != target["scalars"]:
        problems.append("validate's schemas/ holds its file at other scalars")
    return (MISSING, problems) if problems else ("MEASURED_UPDATED", [])


def verify(
    *,
    repo,
    report: dict | None,
    mode: str = "pr",
    has_bench_paths: bool | None = None,
    expect_pr_head: str | None = None,
    expect_tested: str | None = None,
    expect_base: str | None = None,
    uncovered: list[dict] | None = None,
    target_paths: list[str] | None = None,
    schemas: Path | None = None,
    under: str | None = None,
) -> dict:
    """The gate's result: `verdict` PASS or FAIL, the points by class, and every reason it failed for."""
    errors: list[str] = []
    result: dict = {"gate": "verify_bench_contract", "mode": mode, "min_ratio": MIN_RATIO, "errors": errors}
    if under is not None:
        result["under"] = under
    bench_paths = None if report is None else report.get("bench_paths")
    if report is not None and not (
        isinstance(bench_paths, list) and all(isinstance(p, str) for p in bench_paths)
    ):
        errors.append(f"[{MISSING}] report.json does not read as a validation report: no list of bench_paths")
        report, bench_paths = None, None
    declared = None if report is None else bool(bench_paths)
    if declared is None and has_bench_paths is None:
        errors.append(f"[{MISSING}] no report.json, and no --has-bench-paths false to say none is due")
    elif None not in (declared, has_bench_paths) and declared != has_bench_paths:
        errors.append(
            f"[{MISSING}] report.json says has_bench_paths={declared}, the caller {has_bench_paths}"
        )
    has_bench_paths = has_bench_paths if declared is None else declared
    result["has_bench_paths"] = has_bench_paths
    if has_bench_paths and report is None:
        errors.append(f"[{MISSING}] has_bench_paths=true and no report.json: nothing says what was measured")

    # the commits this stage runs are the caller's to state: a report is not taken at its own word. The pull
    # request's head is the commit measured unless the caller names another (validate ran on the merge commit)
    tested = expect_tested
    base = expect_base if report is None or expect_base is not None else report.get("base_sha")
    shas = {"pr_head_sha": expect_pr_head or tested, "tested_sha": tested, "base_sha": base}
    result["shas"] = shas
    if expect_tested is None:
        errors.append("[INVALID CONFIG] --expect-tested is required: the commit this stage checked out")
    if mode == "pr" and expect_base is None:
        errors.append(
            "[INVALID CONFIG] --expect-base is required for a pull request: the base it is judged against"
        )
    if report is not None:
        for name, field, expected in (
            ("tested_sha", "head_sha", expect_tested),
            ("base_sha", "base_sha", expect_base),
        ):
            if expected is not None and report.get(field) != expected:
                errors.append(
                    f"[{MISSING}] report.json's {name} is {report.get(field)}, this stage runs {expected}"
                )
    if tested is not None and not repo.is_commit(tested):
        errors.append(f"[{MISSING}] this checkout has no commit {tested[:12]}")
        tested = None
    if (
        None not in (expect_pr_head, tested)
        and expect_pr_head != tested
        and not repo.is_ancestor(expect_pr_head, tested)
    ):
        # validate runs on the pull request's merge commit, which descends from its head
        errors.append(
            f"[{MISSING}] pr_head_sha {expect_pr_head[:12]} is not the commit measured ({tested[:12]}) or one it "
            "descends from in this checkout"
        )
    if mode == "pr":
        if report is not None and report.get("base_sha") is None:
            errors.append(
                "a pull request is judged against its base: the run was measured without one. Measure again with "
                "`python -m aklr validate --base <base>`"
            )
            base = None
        elif base is not None and tested is not None and not repo.is_ancestor(base, tested):
            errors.append(
                f"base_sha {base[:12]} is not a commit {tested[:12]} descends from in this checkout"
            )
            base = None
        if target_paths:
            errors.append(
                "[INVALID CONFIG] --target-path is for a run without a base: a pull request's points are the diff's"
            )
    elif report is not None and report.get("base_sha") is None:
        result["mode"] = "full_no_base"

    index = SchemaIndex(repo)
    targets: list[dict] = []
    if tested is not None and not (mode == "pr" and base is None):
        try:
            targets = derive_targets(repo, base, tested, list(bench_paths or ()), index, under)
        except ValueError as error:
            errors.append(f"[{MISSING}] {error}")
    if target_paths and mode != "pr":
        if unknown := sorted(set(target_paths) - {t["schema_path"] for t in targets}):
            errors.append(f"[INVALID CONFIG] --target-path names no benched kernel schema: {unknown}")
        targets = [t for t in targets if t["schema_path"] in set(target_paths)]
    registered = {}
    for index_, entry in enumerate(uncovered or ()):
        if not isinstance(entry, dict) or not all(
            isinstance(entry.get(name), str) and entry[name] for name in ("schema_path", "workload_key")
        ):
            errors.append(f"[INVALID CONFIG] uncovered entry {index_} names no schema_path and workload_key")
            continue
        where = (entry["schema_path"], entry["workload_key"])
        if not targets_contract.is_reason(entry.get("reason")):
            # registered, and not said why: the point is not let off
            errors.append(f"an UNCOVERED point needs its reason, a non-empty string: {where[0]} {where[1]}")
            continue
        registered[where] = entry

    bench = _bench(report)
    if schemas is not None and not schemas.is_dir():
        errors.append(
            f"[{MISSING}] no schemas directory at {schemas}: name the one the next stage serves from"
        )
        schemas = None
    records: dict[tuple, dict] = {}
    conflicting: set[tuple] = set()
    for record in bench.get("records", ()):
        where = (record["schema_path"], workload_key(record["workload"]["axes"]))
        if records.setdefault(where, record) != record:
            # report.json is the only account of what was measured: which of two records counts is not for
            # their order to decide
            conflicting.add(where)
    errors += any_size_disagreements(targets, records)
    if has_bench_paths and report is not None and bench.get("min_speedup") != MIN_SPEEDUP:
        errors.append(f"the run planned with AKLR_MIN_SPEEDUP={bench.get('min_speedup')}, not {MIN_SPEEDUP}")

    points = []
    for target in targets:
        where = (target["schema_path"], target["workload_key"])
        record = records.get(where)
        failures: list[str] = []
        if target["change"] != "unchanged":
            change = target["change"]
        elif record is not None and record.get("holds") is True:
            change = "unchanged"
        elif record is None and not target["is_added"] and not target["is_benched"]:
            # a file of the base edited in place where validation benches nothing (its kernel spec, workload key
            # and scalars are the base's): carried over without a measurement, and listed as such
            change = "unchanged"
        elif record is not None and record.get("holds") is False:
            # the same file text, and not held to validation: the base's kernel does not run on this device or
            # toolchain, so the run planned the point as new, and so is it judged here
            change = "unchanged_not_held"
        else:
            # the diff says carried over, and the run does not say so, or says nothing of a schema it had to
            # bench: nothing proves the point, so it is judged as new
            change = "unchanged_unproven"
        target = target | {"change": change}
        is_new = change != "unchanged"
        point = {
            **{k: v for k, v in target.items() if k not in HELD_BACK},
            "class": ("uncovered" if where in registered else "mandatory") if is_new else "renewal",
            "failures": failures,
        }
        if where in registered:
            point["uncovered_reason"] = registered[where].get("reason")
        state, problems = None, []
        if record is None and not is_new:
            state = "NOT_BENCHED"
        elif not has_bench_paths:
            state, problems = NOT_MEASURED, ["the change touches a kernel's schema, and nothing was measured"]
        elif where in conflicting:
            state, problems = (
                MISSING,
                ["report.json holds records of the point that differ: none of them is taken"],
            )
        else:
            state, problems = _artifact(target, record, report or {}, bench, schemas)
        point["artifact_state"] = state
        if record is not None:
            comparison = record.get("comparison") or {}
            point |= {
                "versus": record.get("versus"),
                "threshold": record.get("threshold"),
                "verdict": record.get("verdict"),
                "is_demoted": record.get("is_demoted"),
                "ratio": comparison.get("ratio"),
                "speedup": comparison.get("speedup"),
                "plan": {name: record.get(name) for name in PLAN_FIELDS},
                "any_size_axes": any_size_axes(target, record),
            }
        # a record that carries a plan, or has to, is held to it whether its point is new or carried over
        if record is not None and where not in conflicting and (state in MEASURED or not is_new):
            failures += plan_problems(record, is_pull_request=result["mode"] == "pr", is_changed=is_new)
        if is_new:
            failures += [f"[{state}] {problem}" for problem in problems]
            if record is not None and state in MEASURED:
                failures += any_size_problems(target, record)
                failures += faster_failures(record)
            if state in MEASURED and not failures and tested is not None:
                point["kernel_refs"] = kernel_refs(index, tested, target)
        else:
            # a carried-over point proves nothing of the change, and still has to be the run's and the commit's
            failures += [f"[{state}] {problem}" for problem in problems if state == MISSING]
            if record is not None and (record.get("verdict") != "passed" or record.get("is_demoted")):
                point["demoted"] = True
        point["pass"] = not failures
        points.append(point)

    by_class = {
        name: [p for p in points if p["class"] == name] for name in ("mandatory", "uncovered", "renewal")
    }
    result["points"] = by_class
    result["counts"] = {name: len(listed) for name, listed in by_class.items()}
    result["renewals_demoted"] = [
        f"{p['schema_path']} {p['workload_key']}" for p in by_class["renewal"] if p.get("demoted")
    ]
    result["renewals_not_benched"] = [
        f"{p['schema_path']} {p['workload_key']}"
        for p in by_class["renewal"]
        if p["artifact_state"] == "NOT_BENCHED"
    ]
    result["unmatched_uncovered"] = sorted(
        f"{path} {key}"
        for path, key in registered
        if (path, key) not in {(p["schema_path"], p["workload_key"]) for p in points}
    )
    # admitted at Soft Entry only: listed, never part of what proves this change faster
    result["soft_admissions"] = list(bench.get("soft_admissions", ()))
    checked = by_class["mandatory"] + by_class["uncovered"]
    if has_bench_paths:
        result["measurement_artifact"] = "required"
    elif checked:
        result["measurement_artifact"] = NOT_MEASURED
    else:
        result["measurement_artifact"] = NOT_REQUIRED
    for point in points:
        errors += [
            f"{point['schema_path']} {point['workload_key']}: {failure}" for failure in point["failures"]
        ]
    result["verdict"] = "FAIL" if errors else "PASS"
    return result


TARGET_FIELDS = tuple(targets_contract.TARGET_TYPES)


def served_targets(result: dict) -> dict:
    """What gates/verify_target_served.py reads (gates/targets_contract.py): the points a server of this change must
    serve, each named as the commit's own schema names it, the
    registered points it need not, and, with no point to serve, which of the reasons allowed: so that a list cut
    short is not taken for a change with nothing to look for."""

    def traced(point: dict) -> dict:
        return {name: point.get(name) for name in TARGET_FIELDS}

    passed = result["verdict"] == "PASS"
    mandatory = [traced(p) for p in result["points"]["mandatory"]] if passed else []
    uncovered = (
        [traced(p) | {"reason": p.get("uncovered_reason")} for p in result["points"]["uncovered"]]
        if passed
        else []
    )
    counts = dict(result["counts"])
    reason = None
    if passed and not mandatory:
        if not result["has_bench_paths"]:
            reason = "route_only"
        elif uncovered:
            reason = "all_uncovered"
        elif counts["renewal"]:
            reason = "all_renewal"
        else:
            reason = "no_kernel_points"
    targets = {
        "targets_version": targets_contract.TARGETS_VERSION,
        "shas": dict(result["shas"]),
        "mode": result["mode"],
        "has_bench_paths": result["has_bench_paths"],
        "measurement_artifact": result["measurement_artifact"],
        "bench_contract_verdict": result["verdict"],
        "counts": counts if passed else {"mandatory": 0, "uncovered": 0, "renewal": counts["renewal"]},
        "no_mandatory_reason": reason,
        "mandatory": mandatory,
        "uncovered": uncovered,
    }
    targets["targets_sha256"] = targets_contract.digest(targets)
    return targets


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--repo", required=True, help="the AKLR checkout, holding the base and the commit measured"
    )
    parser.add_argument("--report", help="validate's directory: report.json, and schemas/ where it wrote one")
    parser.add_argument(
        "--schemas",
        help="validate's schemas/, or the AKLR_MEASURED_DIR the next stage serves from; default: <report>/schemas if there",
    )
    parser.add_argument(
        "--mode", choices=("pr", "full"), default="pr", help="full: a run without --base is allowed"
    )
    parser.add_argument("--has-bench-paths", choices=("true", "false"), help="CI's code-lint output")
    parser.add_argument("--pr-head", "--expect-pr-head", dest="expect_pr_head",
                        help="the pull request's head, where it is not the commit measured (its merge commit was)")  # fmt: skip
    parser.add_argument("--expect-tested", required=True, help="the commit this stage checked out")
    parser.add_argument("--expect-base", help="the base the pull request is judged against")
    parser.add_argument(
        "--uncovered", help='json: {"uncovered": [{"schema_path", "workload_key", "reason"}]}'
    )
    parser.add_argument(
        "--target-path", action="append", default=[], help="full mode: only these schemas' points"
    )
    parser.add_argument(
        "--under",
        metavar="DIR",
        help="the run validated the schemas under DIR alone (`aklr validate --under DIR`, as each of CI's test jobs "
        "does): a schema the change touches elsewhere is left to the run of its own directory",
    )
    parser.add_argument("--out-json", help="the gate's result")
    parser.add_argument("--out-targets", help="the points gates/verify_target_served.py must find served")
    args = parser.parse_args()
    directory = Path(args.report) if args.report else None
    schemas = Path(args.schemas) if args.schemas else None
    if schemas is None and directory is not None and (directory / "schemas").is_dir():
        schemas = directory / "schemas"
    uncovered = (_read_json(Path(args.uncovered)) or {}).get("uncovered", []) if args.uncovered else []
    result = verify(
        repo=GitRepo(args.repo),
        report=_read_json(directory / "report.json") if directory else None,
        mode=args.mode,
        has_bench_paths=None if args.has_bench_paths is None else args.has_bench_paths == "true",
        expect_pr_head=args.expect_pr_head,
        expect_tested=args.expect_tested,
        expect_base=args.expect_base,
        uncovered=uncovered,
        target_paths=args.target_path,
        under=args.under,
        schemas=schemas,
    )
    if args.out_json:
        write_json(args.out_json, result)
    if args.out_targets:
        write_json(args.out_targets, served_targets(result))
    counts = result["counts"]
    print(
        f"verify_bench_contract: {result['verdict']} ({result['mode']}, measurement_artifact: "
        f"{result['measurement_artifact']}; {counts['mandatory']} new or edited points, {counts['uncovered']} "
        f"registered uncovered, {counts['renewal']} carried over, {len(result['soft_admissions'])} soft admissions)"
    )
    for error in result["errors"]:
        print(f"  FAIL {error}")
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
