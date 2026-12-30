# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""What the runtime uses on one machine for each workload of each operator, read from the operators'
kernel files impls/<arch>/<id>.json and results files results/<arch>/<machine>/<id>.results.json.

The pages call an operator a contract and a workload a point.
"""

from __future__ import annotations

import importlib
import inspect
import json
import math
import re
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aklr.core.kernel import Kernel, KernelResults, qualified, speedup
from aklr.core.kernel.result import MIN_SPEEDUP, REQUIRED_TASKS, WorkloadResult
from aklr.core.operator import Operator, Workload
from aklr.core.operator.workload import FixedValue, RangeValue, ScalarValue, TensorValue
from aklr.core.platform.device import Machine

PLUGINS = Path("aklr/plugins")
# the machine the published page is of
MACHINE = Machine.MI355X
SERVED = "served"
# a workload's reason when no kernel is used there, worst first: what the pages name
NOT_MEASURED, INACCURATE, NOT_QUALIFIED = "not_measured", "inaccurate", "not_qualified"
# Contract status keys, as section.json's status_counts holds them.
STATUSES = ("ok", "partial", "not-served", "not-measured")
# the subject of the commit publish-aiter writes results with
RESULTS_SUBJECT = re.compile(r"results of run (?P<run>\d+)")


class SchemaErrors(Exception):
    """Kernel or results files that do not load, one error per line."""


@dataclass(frozen=True)
class Measurement:
    """The commit of publish-aiter that last wrote a results file."""

    run_id: str
    # the commit's date, in UTC
    measured_at: str
    # the commit that wrote the file
    commit: str
    hardware: str


@dataclass(frozen=True)
class Context:
    """The publishing run."""

    commit: str
    generated_at: str
    run_id: str
    run_url: str
    repo_url: str
    ref: str
    event: str


@dataclass(frozen=True)
class PointReport:
    # the workload's axes and inputs that vary across the operator's workloads, as text
    dims: dict[str, str]
    # SERVED, else NOT_QUALIFIED, INACCURATE or NOT_MEASURED
    reason: str
    # the kernel used; None when none is
    kernel: str | None
    language: str | None
    path: str | None
    # speedup over the baseline; None when no kernel is used
    speedup: float | None
    microseconds: float | None
    # the used kernel's requires: the runtime skips it where the installed libraries miss them
    requires: dict[str, str] | None
    # kernels with this workload
    candidates: int


@dataclass(frozen=True)
class ContractReport:
    # the operator's name
    contract_id: str
    # the operator's class
    op_type: str
    # the package of its operator.py
    op_package: str
    # the baseline's summary; None: the operator has none
    baseline: str | None
    min_speedup: float
    kernels: int
    # the dims every workload shares
    fixed: dict[str, str]
    points: tuple[PointReport, ...]
    measured: Measurement | None

    @property
    def served(self) -> int:
        return sum(p.reason == SERVED for p in self.points)

    @property
    def speedups(self) -> list[float]:
        return [p.speedup for p in self.points if p.reason == SERVED and p.speedup is not None]

    @property
    def geomean(self) -> float | None:
        speedups = self.speedups
        return math.exp(sum(map(math.log, speedups)) / len(speedups)) if speedups else None

    @property
    def status(self) -> str:
        if self.served == len(self.points):
            return "ok"
        if self.served:
            return "partial"
        if all(p.reason == NOT_MEASURED for p in self.points):
            return "not-measured"
        return "not-served"

    @property
    def group(self) -> str:
        """The op package without ``aklr.`` and ``plugins.``: aiter.ops.rmsnorm, sglang.layers.activation."""
        return re.sub(r"^aklr\.(plugins\.)?", "", self.op_package)


@dataclass(frozen=True)
class Entry:
    """A kernel on one of its workloads: whether the runtime may use it there, and how fast it is."""

    kernel: Kernel
    path: str
    workload: Workload
    # SERVED where qualified, else why not
    verdict: str
    speedup: float | None
    microseconds: float | None


def text(value: object) -> str:
    return str(value).lower() if isinstance(value, bool) else str(value)


def workload_key(workload: Workload) -> str:
    """The workload's axes and inputs as JSON: equal for equal workloads, whatever their traces."""
    data = workload.to_json()
    return json.dumps([data["axes"], data["inputs"]], sort_keys=True)


def workload_dims(workload: Workload) -> dict[str, str]:
    """The workload as text: an axis its size or ``min–max``, a tensor its dtype (``none``: not passed),
    a scalar its value."""
    dims = {}
    for name, value in workload.axes.items():
        if isinstance(value, FixedValue):
            dims[name] = str(value.size)
        elif isinstance(value, RangeValue):
            dims[name] = f"{value.min}–{value.max}"
    for name, value in workload.inputs.items():
        if isinstance(value, TensorValue):
            dims[f"{name}.dtype"] = "none" if value.dtype is None else str(value.dtype).removeprefix("torch.")
        elif isinstance(value, ScalarValue):
            dims[name] = text(value.to_json()["scalar"])
    return dims


def verdict(result: WorkloadResult | None) -> str:
    """SERVED where the runtime may use the kernel, else why not: a required task failed, a required task
    or the timing did not run, or the kernel is not fast enough."""
    if result is None:
        return NOT_MEASURED
    if qualified(result):
        return SERVED
    tasks = [result.task(name) for name in REQUIRED_TASKS]
    if any(task is not None and not task.passed for task in tasks):
        return INACCURATE
    if any(task is None for task in tasks) or speedup(result) is None:
        return NOT_MEASURED
    return NOT_QUALIFIED


def microseconds(result: WorkloadResult) -> float | None:
    performance = result.task("performance")
    milliseconds = performance.metrics.get("kernel_ms") if performance else None
    return None if milliseconds is None else round(milliseconds * 1000, 6)


def summarize(
    operator: type[Operator],
    entries: Iterable[Entry],
    *,
    kernels: int,
    baseline: str | None,
    measured: Measurement | None,
) -> ContractReport:
    """``operator``'s workloads as the runtime serves them from ``entries``: at each, of the kernels
    qualified on a workload containing it, those of a workload fixed in full first, the fastest."""
    entries = list(entries)
    workloads: dict[str, Workload] = {}
    of: dict[str, list[Entry]] = {}
    for e in entries:
        key = workload_key(e.workload)
        workloads.setdefault(key, e.workload)
        of.setdefault(key, []).append(e)
    # a fixed workload contains another only if equal to it: only the others are searched
    not_fixed = [e for e in entries if e.verdict == SERVED and not operator.is_fixed(e.workload)]

    reports = []
    for key, workload in workloads.items():
        here = [e for e in of[key] if e.verdict == SERVED]
        if operator.is_fixed(workload) and not here:
            here = [e for e in not_fixed if e.workload.contains(workload)]
        candidates = len({e.kernel.id for e in of[key]})
        if here:
            best = max(here, key=lambda r: r.speedup or 0)
            row: tuple[Any, ...] = (
                SERVED,
                best.kernel.id,
                best.kernel.language,
                best.path,
                best.speedup,
                best.microseconds,
                dict(best.kernel.requires),
            )
        else:
            reason = min((e.verdict for e in of[key]), key=(NOT_QUALIFIED, INACCURATE, NOT_MEASURED).index)
            row = (reason, None, None, None, None, None, None)
        reports.append((workload_dims(workload), *row, candidates))

    names = list(dict.fromkeys(name for dims, *_ in reports for name in dims))
    shared = {n for n in names if len({dims.get(n) for dims, *_ in reports}) == 1}
    if shared == set(names):  # one workload: keep its axes as its label
        shared -= {name for workload in workloads.values() for name in workload.axes}
    fixed = {n: reports[0][0][n] for n in names if n in shared}
    points = tuple(
        PointReport({n: dims.get(n, "*") for n in names if n not in shared}, *rest) for dims, *rest in reports
    )
    return ContractReport(
        contract_id=operator.name,
        op_type=operator.__name__,
        op_package=operator.__module__.rpartition(".")[0],
        baseline=baseline,
        min_speedup=MIN_SPEEDUP,
        kernels=kernels,
        fixed=fixed,
        points=points,
        measured=measured,
    )


def baseline_summary(operator: type[Operator]) -> str | None:
    """The first sentence of the baseline's docstring, else of its run's, else its class name."""
    baseline = getattr(operator, "baseline", None)
    if baseline is None:
        return None
    run = vars(baseline).get("run")
    doc = vars(baseline).get("__doc__") or (run.__doc__ if run else None)
    if not doc:
        return baseline.__name__
    paragraph = " ".join(inspect.cleandoc(doc).split("\n\n")[0].split())
    paragraph = re.sub(r"``([^`]*)``|`([^`]*)`", lambda m: m[1] or m[2], paragraph)
    return re.split(r"(?<=[.;])\s", paragraph, maxsplit=1)[0].rstrip(".;:,")


def utc(date: str) -> str:
    return datetime.fromisoformat(date).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_measurements(log: str) -> dict[str, Measurement | None]:
    """Each results file's newest commit in ``git log --name-only`` output, newest first, of
    ``%x1e%H%x1f%cI%x1f%s``: its Measurement if publish-aiter's, else None (written by hand)."""
    found: dict[str, Measurement | None] = {}
    for record in log.split("\x1e")[1:]:
        header, *paths = record.strip("\n").split("\n")
        sha, date, subject = header.split("\x1f", 2)
        match = RESULTS_SUBJECT.search(subject)
        for path in filter(None, (p.strip() for p in paths)):
            hardware = Path(path).parent.name
            found.setdefault(path, Measurement(match["run"], utc(date), sha, hardware) if match else None)
    return found


def read_measurements(root: Path, rev: str = "HEAD") -> dict[str, Measurement | None]:
    """``parse_measurements`` of the commits in ``rev``'s history that wrote results files."""
    log = subprocess.run(
        [
            "git",
            "log",
            "--no-renames",
            "--name-only",
            "--format=%x1e%H%x1f%cI%x1f%s",
            rev,
            "--",
            f":(glob){PLUGINS.as_posix()}/**/results/**",
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return parse_measurements(log)


def operators(root: Path) -> list[type[Operator]]:
    """The operators of every operator.py under aklr/plugins, by name, as aklr check finds them."""
    found = []
    for file in sorted((root / PLUGINS).rglob("operator.py")):
        module = importlib.import_module(".".join(file.relative_to(root).with_suffix("").parts))
        found += [
            value
            for value in vars(module).values()
            if isinstance(value, type)
            and issubclass(value, Operator)
            and value.__module__ == module.__name__
            and hasattr(value, "definition")
            and hasattr(value, "name")
        ]
    return sorted(found, key=lambda operator: operator.name)


def read_entries(
    operator: type[Operator], root: Path, machine: Machine, errors: list[str]
) -> tuple[list[Entry], list[str]]:
    """Every workload of the operator's kernels for the machine's arch, judged by their results on the
    machine as the runtime judges them, and the repository paths of the results files read. A results
    file of other code than its kernel's counts as none."""
    directory = Path(inspect.getfile(operator)).parent
    arch = machine.arch
    entries: list[Entry] = []
    results_paths: list[str] = []
    for path in sorted((directory / "impls" / arch).glob("*.json")):
        relative = path.resolve().relative_to(root.resolve()).as_posix()
        try:
            data = json.loads(path.read_text())
            if data["operator"] != operator.name:
                continue
            kernel = Kernel.from_json(path.stem, operator, data)
            if kernel.arch != arch:
                raise ValueError(f"the kernel is for {kernel.arch}, its directory for {arch}")
        except (ValueError, KeyError, TypeError) as e:
            errors.append(f"{relative}: {e}")
            continue
        measured = directory / "results" / arch / machine / f"{kernel.id}.results.json"
        by_workload: dict[str, WorkloadResult] = {}
        if measured.exists():
            measured_relative = measured.resolve().relative_to(root.resolve()).as_posix()
            try:
                results = KernelResults.from_json(operator, json.loads(measured.read_text()))
                if (results.arch, results.machine) != (arch, machine):
                    raise ValueError(
                        f"the results are of {results.arch} {results.machine}, their directory for {arch} {machine}"
                    )
            except (ValueError, KeyError, TypeError) as e:
                errors.append(f"{measured_relative}: {e}")
                continue
            if results.hashes.get("kernel") == kernel.code_hash():
                results_paths.append(measured_relative)
                by_workload = {workload_key(r.workload): r for r in results.results}
        for workload in kernel.workloads:
            result = by_workload.get(workload_key(workload))
            entries.append(
                Entry(
                    kernel=kernel,
                    path=relative,
                    workload=workload,
                    verdict=verdict(result),
                    speedup=speedup(result) if result else None,
                    microseconds=microseconds(result) if result else None,
                )
            )
    return entries, results_paths


def collect(
    root: Path,
    *,
    measurements: Mapping[str, Measurement | None],
    machine: Machine = MACHINE,
) -> list[ContractReport]:
    """Every operator with a kernel for ``machine``'s arch, by name; ``SchemaErrors`` listing the kernel
    and results files that do not load."""
    errors: list[str] = []
    reports = []
    for operator in operators(root):
        entries, results_paths = read_entries(operator, root, machine, errors)
        if not entries:
            continue
        newest = max(
            (m for path in results_paths if (m := measurements.get(path)) is not None),
            key=lambda m: m.measured_at,
            default=None,
        )
        reports.append(
            summarize(
                operator,
                entries,
                kernels=len({e.kernel.id for e in entries}),
                baseline=baseline_summary(operator),
                measured=newest,
            )
        )
    if errors:
        raise SchemaErrors("\n".join(errors))
    return reports
