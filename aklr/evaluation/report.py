# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

from aklr.core.kernel import KernelResults, TaskResult, qualified, speedup
from aklr.core.operator import FixedValue, RangeValue, TensorValue, Value

VERDICTS = {True: "pass", False: "FAIL", None: "measured"}
ONE_LINE_WIDTH = 110  # a JSON dict or list this long or shorter is written on one line, as code is


def write_results(results: KernelResults, directory: Path) -> None:
    """<id>.results.json and <id>.report.txt into directory."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{results.kernel}.results.json").write_text(_dumps(results.to_json()) + "\n")
    (directory / f"{results.kernel}.report.txt").write_text(report(results) + "\n")


def report(results: KernelResults) -> str:
    """A line per workload: its axes and the inputs that differ between the kernel's workloads, each task's
    verdict, the speedup, and whether it qualifies; under it, what went wrong, and a baseline that is wrong or
    raised, for someone to look into.
    """
    shown = [
        {name: _shown(value) for name, value in result.workload.inputs.items()} for result in results.results
    ]
    names = dict.fromkeys(name for inputs in shown for name in inputs)
    differ = [name for name in names if len({inputs.get(name) for inputs in shown}) > 1]
    lines = [
        f"kernel {results.kernel} on {results.arch} ({results.machine or 'no GPU'}), seed {results.seed},"
        f" repeats {results.repeats}"
    ]
    for result, inputs in zip(results.results, shown, strict=True):
        line = [f"{name}={_shown(value)}" for name, value in result.workload.axes.items()]
        line += [f"{name}={inputs[name]}" for name in differ if name in inputs]
        line += [f"{task.task} {_verdict(task)}" for task in result.tasks]
        times = speedup(result)
        if times is not None:
            line.append(f"{times:.2f}x")
        line.append("qualified" if qualified(result) else "not qualified")
        lines.append("  ".join(line))
        lines += [f"    {task.task}: {task.reason}" for task in result.tasks if task.reason]
        lines += [
            f"    {task.task}: CHECK: the baseline is wrong or raised, to be looked into"
            for task in result.tasks
            if task.baseline_passed is False
        ]
    return "\n".join(lines)


def _verdict(task: TaskResult) -> str:
    """pass or FAIL; for a task that only measures, measured, or not measured where it has nothing; for one
    that could not check the kernel, not checked.
    """
    if task.passed is None and not task.metrics:
        return "not measured" if task.task == "performance" else "not checked"
    return VERDICTS[task.passed]


def _shown(value: Value) -> str:
    """A workload's axis or input as the report shows it: a size, a range, a tensor's dtype, a scalar."""
    if isinstance(value, FixedValue):
        return str(value.size)
    if isinstance(value, RangeValue):
        return f"{value.min}..{value.max}"
    if isinstance(value, TensorValue):
        return "none" if value.dtype is None else str(value.dtype).removeprefix("torch.")
    return str(value.to_json()["scalar"])


def _dumps(value: Any, indent: int = 0) -> str:
    """value as JSON, a dict or list on one line when it fits in ONE_LINE_WIDTH, else an entry a line."""
    flat = json.dumps(value)
    if not isinstance(value, dict | list) or indent + len(flat) <= ONE_LINE_WIDTH:
        return flat
    pad = " " * (indent + 2)
    if isinstance(value, dict):
        entries = [f"{pad}{json.dumps(key)}: {_dumps(item, indent + 2)}" for key, item in value.items()]
        return "{\n" + ",\n".join(entries) + "\n" + " " * indent + "}"
    entries = [pad + _dumps(item, indent + 2) for item in value]
    return "[\n" + ",\n".join(entries) + "\n" + " " * indent + "]"
