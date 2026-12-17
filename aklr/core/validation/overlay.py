###############################################################################
# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

from pydantic import TypeAdapter

from aklr.core.contract.fastkey import FastKeyCodec
from aklr.core.contract.op import OpContract
from aklr.core.contract.registry import ContractRegistry
from aklr.core.contract.spec import axes_text
from aklr.core.platform import env
from aklr.core.platform.device import DeviceTarget
from aklr.core.runtime.builder import RunnableMetadata
from aklr.core.validation.command import DEFAULT_REPORT_DIR
from aklr.core.validation.report import PlatformRecord, ValidationReport
from aklr.core.validation.validators import BenchReport, ValidationScope
from aklr.core.validation.validators.bench._plan._incumbent_pool import IncumbentPool
from aklr.core.validation.validators.bench._plan._plan import SchemaPlan
from aklr.core.validation.validators.report._finding import FindingRaised
from aklr.core.validation.validators.workload_key import WorkloadKey

__all__ = ["MANIFEST_NAME", "OVERLAY_NAME", "main"]

OVERLAY_NAME: Final = "rl-measured-overlay"
MANIFEST_NAME: Final = "measurement_manifest.json"
_MANIFEST_VERSION: Final = 1


def _read_report(directory: Path) -> dict[str, Any]:
    path = directory / "report.json"
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{path} does not read as a validation report: {error}") from error
    if not isinstance(report, dict) or "head_sha" not in report or "bench_paths" not in report:
        raise ValueError(f"{path} does not read as a validation report: no head_sha or bench_paths")
    return report


def _scope(report: dict[str, Any]) -> ValidationScope:
    scope = ValidationScope.of_working_tree(report["base_sha"], ())
    paths = tuple(scope.root / path for path in report["bench_paths"])
    scope = replace(scope, schema_paths=paths, bench_paths=paths)
    tested, base = report["head_sha"], report["base_sha"]
    if scope.head_sha != tested:
        raise ValueError(
            f"the report measured {tested[:12]}, this checkout is at {scope.head_sha[:12]}:"
            " check out the commit validate ran on"
        )
    if scope.base_sha != base:
        raise ValueError(f"the report's base {base[:12]} is no ancestor of this checkout")
    return scope


def _point_plans(
    scope: ValidationScope, path: str, schema: OpContract, target: DeviceTarget, is_released: bool
) -> list[dict[str, Any]]:
    registry = ContractRegistry.default()
    contract = registry.get(schema.contract_id)
    baseline_type = type(contract.baseline)
    baseline = f"{baseline_type.__module__}.{baseline_type.__qualname__}"
    pool = IncumbentPool.read(scope, path, schema, target, env.AKLR_MIN_SPEEDUP, baseline)
    calls = {str(WorkloadKey.from_workload(w)): () for w in schema.workloads}
    plan = SchemaPlan.from_schema(path, pool, is_released, calls)
    codec = FastKeyCodec.from_contract(contract)
    kernel = schema.kernel
    kernel_ref = RunnableMetadata(
        build_type=kernel.language,
        contract_id=schema.contract_id,
        schema_name=schema.name,
        content_hash=kernel.content_hash,
    ).kernel_ref
    points = []
    for workload, planned in zip(schema.workloads, plan.workloads, strict=True):
        traced = codec.to_point(codec.to_fast_key(schema.point(workload.axes)))
        points.append(
            {
                "schema_path": path,
                "contract_id": schema.contract_id,
                "kernel_hash": kernel.content_hash,
                "kernel_ref": kernel_ref,
                "workload_key": str(planned.key),
                "scenario": contract.name_at(traced),
                "point": axes_text(traced.axes),
                "any_size_axes": [name for name, axis in contract.axes.items() if axis.any_size],
                "scalars": dict(workload.scalars),
                "is_released": is_released,
                "defends": pool.defends(workload),
                "holds": pool.holds(workload),
                "versus": planned.opponent.label,
                "expected_threshold": planned.threshold.value,
                "admission": planned.admission.value,
            }
        )
    return points


def _digest(files: dict[str, str]) -> str:
    lines = "".join(f"{path}\0{digest}\n" for path, digest in files.items())
    return hashlib.sha256(lines.encode()).hexdigest()


def write_overlay(report_directory: Path, out: Path, pr_head_sha: str | None) -> dict[str, Any]:
    raw = _read_report(report_directory)
    scope = _scope(raw)
    platform = TypeAdapter(PlatformRecord).validate_python(raw["platform"])
    bench_json = next((v for v in raw.get("validators", ()) if v.get("name") == "bench"), None)
    bench = None if bench_json is None else TypeAdapter(BenchReport).validate_python(bench_json)
    bench_paths = tuple(raw["bench_paths"])
    sparse: dict[str, OpContract] = {}
    if bench is not None:
        sparse = ValidationReport(
            head_sha=raw["head_sha"],
            base_sha=raw["base_sha"],
            platform=platform,
            schema_paths=tuple(raw.get("schema_paths", bench_paths)),
            bench_paths=bench_paths,
            validators=(bench,),
        ).measured_schemas(scope.root)
    target = DeviceTarget.from_names(platform.arch, platform.hardware)
    is_released = scope.base_sha is not None and not scope.is_first_release
    registry = ContractRegistry.default()
    overlay = out / OVERLAY_NAME
    shutil.rmtree(overlay, ignore_errors=True)
    overlay.mkdir(parents=True)
    points: list[dict[str, Any]] = []
    files: dict[str, str] = {}
    unplanned: dict[str, str] = {}
    for path in bench_paths:
        try:
            schema = registry.parse_schema((scope.root / path).read_bytes(), path)
        except (OSError, ValueError) as error:
            unplanned[path] = f"the schema does not parse: {error}"
            continue
        if not schema.kernel.sources:
            continue
        if not target.is_complete:
            unplanned[path] = f"unknown device {platform.arch}/{platform.hardware}"
            continue
        try:
            planned = _point_plans(scope, path, schema, target, is_released)
        except FindingRaised as failure:
            unplanned[path] = f"{failure.code}: {failure.detail}"
            continue
        measured = None if bench is None else bench.evaluations.get(path)
        state = "NOT_MEASURED"
        if bench is not None and path in bench.skipped_schemas:
            state = "SKIPPED"
        elif measured is not None:
            state = "MEASURED_UPDATED" if path in sparse else "MEASURED_UNCHANGED"
            text = schema.with_measurements(measured).schema_text()
            written = overlay / path
            written.parent.mkdir(parents=True, exist_ok=True)
            written.write_text(text, encoding="utf-8")
            files[path] = hashlib.sha256(text.encode()).hexdigest()
        for point in planned:
            evaluation = None if measured is None else measured[point["workload_key"]]
            point["artifact_state"] = state
            point["measured"] = (
                None
                if evaluation is None
                else {
                    "accuracy": evaluation.accuracy,
                    "speedup": evaluation.speedup,
                    "microseconds": evaluation.microseconds,
                }
            )
        points += planned
    files = dict(sorted(files.items()))
    manifest = {
        "manifest_version": _MANIFEST_VERSION,
        "pr_head_sha": pr_head_sha or raw["head_sha"],
        "tested_sha": raw["head_sha"],
        "base_sha": raw["base_sha"],
        "mode": "full_no_base" if raw["base_sha"] is None else "pr_incremental",
        "is_first_release": scope.is_first_release,
        "has_bench_paths": bool(bench_paths),
        "bench_paths": list(bench_paths),
        "platform": {"arch": platform.arch, "hardware": platform.hardware},
        "min_speedup": env.AKLR_MIN_SPEEDUP,
        "bars": {} if bench is None else dict(bench.bars),
        "bench_status": None if bench is None else bench.status,
        "overlay_dir": OVERLAY_NAME,
        "overlay_files": files,
        "overlay_sha256": _digest(files),
        "points": points,
        "soft_admissions": [] if bench is None else list(bench.soft_admissions),
        "skipped_schemas": {} if bench is None else dict(bench.skipped_schemas),
        "unplanned_schemas": unplanned,
    }
    (out / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m aklr overlay")
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        metavar="DIR",
        help="the directory python -m aklr validate wrote, in the checkout it measured",
    )
    parser.add_argument(
        "--out", type=Path, metavar="DIR", help="where to write (default: the report directory)"
    )
    parser.add_argument(
        "--pr-head",
        metavar="SHA",
        help="the pull request's head commit, where validate ran on its merge commit (default: the commit measured)",
    )
    args = parser.parse_args(argv)
    try:
        manifest = write_overlay(args.report, args.out or args.report, args.pr_head)
    except ValueError as error:
        parser.error(str(error))
    out = args.out or args.report
    states = [point["artifact_state"] for point in manifest["points"]]
    print(
        f"overlay of {len(manifest['overlay_files'])} schemas, {len(states)} points"
        f" ({sum(state.startswith('MEASURED') for state in states)} measured): {out / MANIFEST_NAME}"
    )
    return 0
