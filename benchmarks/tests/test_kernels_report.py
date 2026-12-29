# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import dataclasses
import importlib
import inspect
import json
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("torch")

from kernels_report import report_render  # noqa: E402 - after the importorskip of torch, which aklr needs
from kernels_report.data_collect import (  # noqa: E402 - after the importorskip of torch, which aklr needs
    INACCURATE,
    NOT_MEASURED,
    NOT_QUALIFIED,
    SERVED,
    Context,
    Measurement,
    baseline_summary,
    parse_measurements,
    read_entries,
    summarize,
)
from kernels_report.report_render import (
    write_section,  # noqa: E402 - after the importorskip of torch, which aklr needs
)

from aklr.core.kernel import Kernel  # noqa: E402 - after the importorskip of torch, which aklr needs
from aklr.core.kernel.result import (
    REQUIRED_TASKS,  # noqa: E402 - after the importorskip of torch, which aklr needs
)
from aklr.core.platform.device import (
    Machine,  # noqa: E402 - after the importorskip of torch, which aklr needs
)

MACHINE = Machine.MI355X
ARCH = MACHINE.arch
OPERATOR = '''
import torch

from aklr.core.operator import Axis, Baseline, Definition, Initializer, Operator, Reference, Scalar, Tensor
from aklr.core.operator.criteria import FP32_TOLERANCE

F32 = (torch.float32,)
m = Axis(name="m", description="rows")
k = Axis(name="k", description="columns")


class SumReference(Reference):
    criteria = {"y": {torch.float32: FP32_TOLERANCE}}

    def run(self, a, b, negate=False):
        return -(a + b) if negate else a + b


class SumBaseline(Baseline):
    """torch's ``a + b``. Nothing faster."""

    def run(self, a, b, negate=False):
        return -(a + b) if negate else a + b


class Sum(Operator):
    name = "fake.sum@1"
    requires: dict[str, str] = {}
    definition = Definition(
        description="y = a + b",
        inputs={
            "a": Tensor(shape=(m, k), dtypes=F32, description="a"),
            "b": Tensor(shape=(m, k), dtypes=F32, description="b"),
            "negate": Scalar(type=bool, description="negated", optional=True, default=False),
        },
        outputs={"y": Tensor(shape=(m, k), dtypes=F32, description="the sum", mutable=True)},
    )
    reference = SumReference
    baseline = SumBaseline
    initializer = Initializer
'''
MEASUREMENT = Measurement("44", "2026-12-28T08:27:49Z", "1" * 40, "MI355X")


@pytest.fixture
def operator(tmp_path, monkeypatch):
    """Sum, defined in tmp_path/fakeop/operator.py: its kernels and results go beside it."""
    package = tmp_path / "fakeop"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "operator.py").write_text(textwrap.dedent(OPERATOR))
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in ("fakeop", "fakeop.operator"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module("fakeop.operator").Sum


def workload(m: int | tuple[int, int]) -> dict:
    float32 = {"tensor": {"dtype": "float32"}}
    inputs = {"a": float32, "b": float32, "negate": {"scalar": False}}
    if isinstance(m, int):
        return {"operator": "fake.sum@1", "axes": {"m": {"fixed": m}, "k": {"fixed": 8}}, "inputs": inputs}
    axes = {"m": {"range": list(m)}, "k": {"fixed": 8}}
    return {"operator": "fake.sum@1", "axes": axes, "inputs": inputs, "traces": ["traces/m.json"]}


def add(operator, kernel_id, measured, *, machine=MACHINE, stale=False):
    """A kernel for the workloads of measured, (m, speedup or None for untimed, tasks failed), and its
    results on machine; none where measured gives no speedup for any workload."""
    directory = Path(inspect.getfile(operator)).parent
    kernel = {
        "operator": "fake.sum@1",
        "description": "made up for a test",
        "authors": [],
        "arch": ARCH,
        "workloads": [workload(m) for m, *_ in measured],
        "language": "triton",
        "requires": {"triton": ">=3.8"},
        "entry": "kernel.py::run",
        "sources": {"kernel.py": f"def run(a, b, negate=False):\n    return a + b  # {kernel_id}\n"},
    }
    (directory / "impls" / ARCH).mkdir(parents=True, exist_ok=True)
    (directory / "impls" / ARCH / f"{kernel_id}.json").write_text(json.dumps(kernel))
    code_hash = "stale" if stale else Kernel.from_json(kernel_id, operator, kernel).code_hash()
    results = []
    for m, times, failed in measured:
        tasks = [{"task": task, "passed": task not in failed, "metrics": {}} for task in REQUIRED_TASKS]
        metrics = {} if times is None else {"kernel_ms": 0.002, "baseline_ms": 0.002 * times}
        results.append(
            {
                "workload": workload(m),
                "tasks": [*tasks, {"task": "performance", "passed": None, "metrics": metrics}],
            }
        )
    data = {
        "kernel": kernel_id,
        "arch": ARCH,
        "machine": machine,
        "seed": 0,
        "repeats": 1,
        "hashes": {"kernel": code_hash, "traces": {}},
        "results": results,
    }
    (directory / "results" / ARCH / machine).mkdir(parents=True, exist_ok=True)
    (directory / "results" / ARCH / machine / f"{kernel_id}.results.json").write_text(json.dumps(data))


def report_of(operator, tmp_path, errors=None):
    entries, results = read_entries(operator, tmp_path, MACHINE, [] if errors is None else errors)
    kernels = len({e.kernel.id for e in entries})
    return summarize(
        operator, entries, kernels=kernels, baseline=baseline_summary(operator), measured=None
    ), results


def test_each_workload_reports_what_the_runtime_uses(operator, tmp_path):
    add(operator, "0000000a", [(1, 1.3, ()), (2, 1.02, ())])
    add(operator, "0000000b", [(1, 1.5, ()), (4, 2.0, ("correctness",))])
    add(operator, "0000000c", [(8, 3.0, ())], stale=True)
    add(operator, "0000000d", [((16, 64), 1.2, ())])
    add(operator, "0000000e", [(32, 1.01, ()), (128, None, ())])
    add(operator, "0000000f", [(256, 2.0, ())], machine=Machine.MI350X)

    report, results = report_of(operator, tmp_path)

    points = {p.dims["m"]: p for p in report.points}
    assert {m: p.reason for m, p in points.items()} == {
        "1": SERVED,
        "2": NOT_QUALIFIED,
        "4": INACCURATE,
        "8": NOT_MEASURED,  # results of other code
        "16–64": SERVED,
        "32": SERVED,  # by the kernel of a range containing it, as the runtime does
        "128": NOT_MEASURED,  # not timed
        "256": NOT_MEASURED,  # measured on another machine only
    }
    assert (points["1"].kernel, points["1"].candidates) == ("0000000b", 2)
    assert points["1"].speedup == pytest.approx(1.5) and points["1"].microseconds == pytest.approx(2.0)
    assert points["1"].path == "fakeop/impls/gfx950/0000000b.json"
    assert points["1"].requires == {"triton": ">=3.8"}
    assert (points["32"].kernel, points["32"].speedup) == ("0000000d", pytest.approx(1.2))
    assert report.fixed == {"k": "8", "a.dtype": "float32", "b.dtype": "float32", "negate": "false"}
    assert (report.contract_id, report.op_type, report.group, report.kernels) == (
        "fake.sum@1",
        "Sum",
        "fakeop",
        6,
    )
    assert (report.status, report.served, report.min_speedup) == ("partial", 3, 1.05)
    assert report.baseline == "torch's a + b"
    assert sorted(results) == [f"fakeop/results/gfx950/MI355X/0000000{i}.results.json" for i in "abde"]


def test_files_that_do_not_load_are_errors(operator, tmp_path):
    add(operator, "0000000a", [(1, 1.3, ())])
    results = tmp_path / "fakeop/results/gfx950/MI355X/0000000a.results.json"
    results.write_text(json.dumps(json.loads(results.read_text()) | {"machine": "MI350X"}))
    (tmp_path / "fakeop/impls/gfx950/0000000b.json").write_text(json.dumps({"operator": "fake.sum@1"}))

    errors = []
    report_of(operator, tmp_path, errors)

    assert len(errors) == 2
    assert errors[0].startswith(
        "fakeop/results/gfx950/MI355X/0000000a.results.json: the results are of gfx950 MI350X"
    )
    assert errors[1].startswith("fakeop/impls/gfx950/0000000b.json: ")


def test_measurements_take_each_results_file_from_its_newest_commit():
    path = "aklr/plugins/aiter/ops/rmsnorm/results/gfx950/MI355X/{}.results.json"
    log = (
        f"\x1e{'1' * 40}\x1f2026-12-28T08:27:49+00:00\x1fperf(plugins/aiter): results of run 44 (#956)\n\n"
        f"{path.format('a')}\n"
        f"\x1e{'2' * 40}\x1f2026-12-25T20:23:00+08:00\x1ffeat(sglang): kernels evaluated by hand (#873)\n\n"
        f"{path.format('a')}\n{path.format('b')}\n"
        f"\x1e{'3' * 40}\x1f2026-12-20T11:21:21+08:00\x1fperf(plugins/aiter): results of run 43 (#800)\n\n"
        f"{path.format('b')}\n{path.format('c')}\n"
    )

    found = parse_measurements(log)

    assert found[path.format("a")] == MEASUREMENT
    assert found[path.format("b")] is None  # its results are the hand-written ones
    assert found[path.format("c")] == Measurement("43", "2026-12-20T03:21:21Z", "3" * 40, "MI355X")


def test_the_pages_render_the_reports_and_read_them_back(operator, tmp_path):
    add(operator, "0000000a", [(1, 1.3, ()), (2, 1.02, ())])
    report, _ = report_of(operator, tmp_path)
    report = dataclasses.replace(report, measured=MEASUREMENT)
    out = tmp_path / "kernels"
    context = Context(
        "c" * 40, "2026-12-28T09:00:00Z", "45", "", "https://github.com/o/r", "refs/heads/main", "push"
    )

    write_section(out, [report], context)

    section = json.loads((out / "section.json").read_text())
    assert section["status_counts"] == {"partial": 1}
    page = (out / "contracts/fake.sum-1.html").read_text()
    assert "1.300" in page and "0000000a" in page and "1.020" not in page
    assert "contracts/fake.sum-1.html" in (out / "index.html").read_text()
    reports, _ = report_render.read_state(out, context.repo_url)
    assert reports == [report]
