# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from collections import Counter
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any, Final

from aklr.core.aot import Outcome, Toolchain, Unit, build, pack
from aklr.core.platform.device import DeviceTarget
from aklr.core.validation.command import add_scope_arguments, scope_of
from aklr.core.validation.validators import BenchValidator, Progress
from aklr.core.validation.validators.bench import BuiltKernel, InputSampler, OpBench, SchemaPlan

__all__ = ["main", "units"]

_WORKLOADS_PER_UNIT: Final = 8


def compile_candidate(
    schema_file: Path, path: str, workloads: Sequence[tuple[dict[str, int], tuple[Any, ...]]]
) -> None:
    import torch

    from aklr.core.contract.registry import ContractRegistry

    schema = ContractRegistry.default().parse_schema(schema_file.read_bytes(), path)
    candidate = BuiltKernel.build(schema, "cuda:0")
    with torch.no_grad():
        for axes, trace_calls in workloads:
            sampler = InputSampler(schema, axes, trace_calls, draws_data=False)
            for trial in range(len(trace_calls) or 1):
                candidate.bind(sampler.draw(trial, 0, "cpu"), axes, sampler.sizes_of(trial))()


def units(plans: Sequence[SchemaPlan], root: Path) -> tuple[list[Unit], list[Outcome]]:
    compiled, refused = [], []
    for plan in sorted(plans, key=lambda plan: -len(plan.workloads)):
        if plan.findings:
            refused.append(Outcome(plan.path, "failed", plan.findings[0].detail))
        elif plan.skipped is None and plan.schema.kernel.language in Toolchain.names():
            ranks = OpBench.for_op(plan.schema.op_type).ranks(plan.schema)
            if ranks > 1:
                refused.append(Outcome(plan.path, "unsupported", f"runs on {ranks} ranks"))
                continue
            workloads = [(w.key.axes, w.trace_calls) for w in plan.workloads]
            for first in range(0, len(workloads), _WORKLOADS_PER_UNIT):
                part = workloads[first : first + _WORKLOADS_PER_UNIT]
                run = partial(compile_candidate, root / plan.path, plan.path, part)
                compiled.append(Unit(f"{plan.path}#{first}", plan.schema.kernel.language, run))
    return compiled, refused


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m aklr aot")
    add_scope_arguments(parser)
    parser.add_argument("--root", type=Path, required=True, help="the directory of the caches")
    parser.add_argument("--target", default="gfx950/MI355X", metavar="ARCH/MODEL")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="kernels compiled at a time")
    parser.add_argument("--timeout", type=float, default=3600.0, help="seconds a unit may compile for")
    parser.add_argument("--wheel", type=Path, metavar="DIR", help="pack the caches into a wheel in DIR")
    parser.add_argument("--report", type=Path, help="write the outcomes here, as JSON")
    args = parser.parse_args(argv)
    try:
        scope = scope_of(args)
    except ValueError as error:
        parser.error(str(error))
    target = DeviceTarget.from_names(*args.target.split("/"))
    plans = BenchValidator((), num_trials=args.num_trials).plan(scope, target)
    compiled, outcomes = units(plans, scope.root)
    progress = Progress("aot")
    progress.write(f"compiling {len(compiled)} units for {target} under {args.root}")
    for outcome in build(compiled, target, args.root, workers=args.workers, timeout=args.timeout):
        outcomes.append(outcome)
        progress.write(f"{outcome.status} {outcome.name} in {outcome.seconds:.1f} s {outcome.reason}")
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps([dataclasses.asdict(o) for o in outcomes], indent=2) + "\n")
    counts = Counter(outcome.status for outcome in outcomes)
    progress.write(", ".join(f"{counts[status]} {status}" for status in ("built", "unsupported", "failed")))
    if counts["failed"]:
        return 1
    if args.wheel is not None:
        args.wheel.mkdir(parents=True, exist_ok=True)
        progress.write(f"packed {pack(args.root, target, args.wheel)}")
    return 0
