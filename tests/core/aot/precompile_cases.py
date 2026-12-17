# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import subprocess
from pathlib import Path

from aklr.core import aot
from aklr.core.platform.device import DeviceTarget
from aklr.core.validation.validators.bench import CompileRequest

REPOSITORY = Path(__file__).resolve().parents[3]
COMPILE = aot.compile

MI355X = DeviceTarget.from_names("gfx950", "MI355X")


def committed(checkout):
    """Commits ``checkout``; its head."""
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(checkout)]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "--allow-empty", "-m", "toy"]):
        subprocess.run(git + args, check=True)
    return subprocess.run(
        git + ["rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()


def scope_of(checkout, paths):
    from aklr.core.validation import ValidationScope

    return ValidationScope(checkout, committed(checkout), None, tuple(paths), tuple(paths))


def precompiled(scope, *, timed=True, **options):
    from aklr.core.validation import BenchValidator

    stats = BenchValidator((), timed=timed).precompile(scope, MI355X, **options)
    return stats, {outcome["key"]: outcome for outcome in stats["outcomes"]}


def toy_gemm(checkout, name, source, language="triton"):
    from tests.op_case import KERNEL_TARGET, OpCase

    case = OpCase.of("gemm@1.0")
    workloads = [
        case.contract.workload_for(case.point.model_copy(update={"axes": case.point.axes | {"m": m}}), {})
        for m in (1, 2, 3)
    ]
    kernel = {
        "language": language,
        "targets": [KERNEL_TARGET],
        "requires": {language: ">=0"},
        "entry_point": "kernel.py::run",
        "sources": [{"path": "kernel.py", "content": source}],
    }
    schema = case.contract.narrow(case.point, workloads=workloads, kernel=kernel)
    path = checkout / f"aklr/plugins/aiter/provider/gemm/impls/{language}/{name}/{0:016}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(schema.schema_text(), encoding="utf-8")
    return path


def requested(monkeypatch, checkout, paths, *, timed=True, plans=None):
    """What precompiling ``paths`` (or ``plans``) asks aot.compile for, compiling nothing, and its stats."""
    from aklr.core.validation import BenchValidator

    asked = []

    def compile_batch(items, *, target, **options):
        asked.extend(items)
        return ()

    monkeypatch.setattr(aot, "compile", compile_batch)
    monkeypatch.setenv("GPU_ARCHS", "gfx950")
    if plans is not None:
        monkeypatch.setattr(BenchValidator, "plan", lambda self, scope, target: plans)
    stats = BenchValidator((), timed=timed).precompile(scope_of(checkout, paths), MI355X)
    return asked, stats


def requests_in(asked):
    return {(item.key, item.role): item for item in asked if isinstance(item, CompileRequest)}
