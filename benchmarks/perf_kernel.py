# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Collects how much faster each of AKLR's kernels is, from the results that CI keeps in aklr/plugins.

    python3 benchmarks/perf_kernel.py --out <directory>

It runs no kernel and needs no GPU. It writes a result.json for each operator on each type of machine.
"""

import argparse
import json
import os
import statistics
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from aklr.core.kernel import Kernel, TaskResult, WorkloadResult, qualified, speedup

_REPO = Path(__file__).resolve().parents[1]
_PLUGINS = _REPO / "aklr/plugins"
_SUMMARY = {"Average": statistics.geometric_mean, "Slowest": min, "Fastest": max}


def _read_operators() -> dict[tuple[str, str], list[dict[str, Any]]]:
    """The kernels of each (operator, machine) that has results.

    A kernel is its json file, with its "module" and the file of its "results", None without one.
    """
    results = set(_PLUGINS.glob("**/results/*/*/*.results.json"))
    machines = {(file.parts[-3], file.parts[-2]) for file in results}
    operators = defaultdict(list)
    for file in sorted(_PLUGINS.glob("**/impls/*/*.json")):
        kernel = json.loads(file.read_text())
        directory, arch = file.parents[2], file.parent.name
        # aiter/ops/rmsnorm -> ops/rmsnorm, sglang/models/glm53/dsa/attend -> models/glm53
        kernel["module"] = "/".join(directory.relative_to(_PLUGINS).parts[1:3])
        for machine in (machine for of_arch, machine in machines if of_arch == arch):
            file_here = directory / "results" / arch / machine / f"{file.stem}.results.json"
            kernel_here = kernel | {"results": file_here if file_here in results else None}
            operators[kernel["operator"], machine].append(kernel_here)
    return {key: kernels for key, kernels in operators.items() if any(k["results"] for k in kernels)}


def _describe(operator: str, machine: str, kernels: list[dict[str, Any]]) -> dict[str, Any]:
    """An operator's result.json."""
    used = [kernel for kernel in kernels if kernel["results"] and _is_up_to_date(kernel)]
    workloads = set()
    best: dict[str, WorkloadResult] = {}  # of each workload, the kernel that AKLR uses
    for kernel in used:
        for result in json.loads(kernel["results"].read_text())["results"]:
            tasks = tuple(TaskResult.from_json(task) for task in result["tasks"])
            measured = WorkloadResult(workload=result["workload"], tasks=tasks)
            key = json.dumps([result["workload"]["axes"], result["workload"]["inputs"]])
            workloads.add(key)
            # Where the library's own kernel is wrong, AKLR's is used at any speed: nothing to compare.
            if not qualified(measured) or any(task.baseline_passed is False for task in tasks):
                continue
            if key not in best or speedup(measured) > speedup(best[key]):
                best[key] = measured
    speedups = [speedup(measured) for measured in best.values()]
    time, commit = _last_change([str(kernel["results"]) for kernel in kernels if kernel["results"]])
    return {
        "section": "Perf-Kernel",
        "model": operator,
        "framework": operator.split(".")[0],
        "machine": machine.lower(),
        "module": kernels[0]["module"],
        "time": time,
        "versions": {"aklr": commit},
        "error": None,
        "counts": {"Kernels": len(kernels), "Workloads": len(workloads)},
        "languages": Counter(kernel["language"] for kernel in kernels),
        "table": {
            "Kernels used": f"{len(used)}/{len(kernels)}",
            "Workloads": f"{len(workloads):,}",
            **{name: f"{summarize(speedups):.2f}x" for name, summarize in _SUMMARY.items() if speedups},
        },
        "details": _workload_times(list(best.values())) if best else {},
    }


def _is_up_to_date(kernel: dict[str, Any]) -> bool:
    """Whether the results are of the kernel's present code. AKLR does not use it otherwise."""
    fields = {name: kernel[name] for name in ("operator", "arch", "language", "requires", "entry", "sources")}
    code = Kernel(
        id="",
        description="",
        authors=(),
        workloads=(),
        compile_flags=tuple(kernel.get("compile_flags", ())),
        **fields,
    )
    return json.loads(kernel["results"].read_text())["hashes"]["kernel"] == code.code_hash()


def _last_change(files: list[str]) -> list[str]:
    """The time, in UTC, and the commit."""
    log = ["git", "-C", str(_REPO), "log", "-1", "--date=iso-strict-local", "--format=%cd %h", "--", *files]
    return subprocess.check_output(log, text=True, env=os.environ | {"TZ": "UTC"}).split()


def _workload_times(results: list[WorkloadResult]) -> dict[str, Any]:
    """The time of each workload without and with AKLR. It is named by the axes that vary, if any do."""
    axes = [
        {name: _format_size(size) for name, size in result.workload["axes"].items()} for result in results
    ]
    names = dict.fromkeys(name for sizes in axes for name in sizes)  # a workload may lack some of them
    varying = [name for name in names if len({sizes.get(name) for sizes in axes}) > 1] or list(names)
    details: dict[str, Any] = {"off": {}, "on": {}}
    seen: Counter[str] = Counter()
    for result, sizes in zip(results, axes, strict=True):
        workload = ", ".join(f"{name}={sizes[name]}" for name in varying if name in sizes)
        seen[workload] += 1
        if seen[workload] > 1:  # the same axes with inputs of other dtypes
            workload += f" ({seen[workload]})"
        times = result.task("performance").metrics
        details["off"][workload] = {"Time (us)": 1000 * times["baseline_ms"]}
        details["on"][workload] = {"Time (us)": 1000 * times["kernel_ms"]}
    return details


def _format_size(size: dict[str, Any]) -> str:
    """{"fixed": 8} -> 8, {"range": [1, 8]} -> 1-8."""
    return str(size["fixed"]) if "fixed" in size else "{}-{}".format(*size["range"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    for (operator, machine), kernels in _read_operators().items():
        directory = args.out / f"{machine}.{operator}"
        directory.mkdir()
        result = _describe(operator, machine, kernels)
        (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
