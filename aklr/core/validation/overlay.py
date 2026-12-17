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
from pathlib import Path, PurePosixPath
from typing import Any, Final

from pydantic import TypeAdapter

from aklr.core.contract.fastkey import FastKeyCodec
from aklr.core.contract.op import OpContract
from aklr.core.contract.registry import ContractRegistry
from aklr.core.contract.spec import axes_text
from aklr.core.platform.device import DeviceTarget
from aklr.core.runtime.builder import RunnableMetadata
from aklr.core.validation.command import DEFAULT_REPORT_DIR
from aklr.core.validation.report import PlatformRecord, ValidationReport
from aklr.core.validation.validators import BenchReport, ValidationScope
from aklr.core.validation.validators.workload_key import WorkloadKey

__all__ = ["MANIFEST_NAME", "OVERLAY_NAME", "main"]

OVERLAY_NAME: Final = "rl-measured-overlay"
MANIFEST_NAME: Final = "measurement_manifest.json"
_MANIFEST_VERSION: Final = 1
_PLAN_FIELDS: Final = ("is_released", "defends", "holds", "versus", "threshold", "admission")


def _read_report(directory: Path) -> dict[str, Any]:
    path = directory / "report.json"
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{path} does not read as a validation report: {error}") from error
    if not isinstance(report, dict) or "head_sha" not in report or "bench_paths" not in report:
        raise ValueError(f"{path} does not read as a validation report: no head_sha or bench_paths")
    return report


def _check_bench_paths(root: Path, paths: Any) -> None:
    if not isinstance(paths, list) or not all(isinstance(path, str) for path in paths):
        raise ValueError("the report's bench_paths are not a list of paths")
    for path in paths:
        pure = PurePosixPath(path)
        if (
            pure.is_absolute()
            or ".." in pure.parts
            or pure.as_posix() != path
            or ValidationScope.path_kind(path) != "schema_data"
        ):
            raise ValueError(
                f"the report's bench path {path!r} is not a schema file's path in the repository"
            )
        file = root / path
        if not file.is_file() or file.resolve() != root.resolve() / path:
            raise ValueError(
                f"the report's bench path {path!r} is not a file of this checkout, or is behind a link"
            )


def _scope(report: dict[str, Any]) -> ValidationScope:
    tested, base = report["head_sha"], report["base_sha"]
    scope = ValidationScope.of_working_tree(base, ())
    _check_bench_paths(scope.root, report["bench_paths"])
    if scope.head_sha != tested:
        raise ValueError(
            f"the report measured {tested[:12]}, this checkout is at {scope.head_sha[:12]}:"
            " check out the commit validate ran on"
        )
    if scope.base_sha != base:
        raise ValueError(f"the report's base {base[:12]} is no ancestor of this checkout")
    edited = set(ValidationScope.of_working_tree(tested, ()).changed_paths()) & set(report["bench_paths"])
    if edited:
        raise ValueError(
            f"the working tree's {', '.join(sorted(edited))} is not the file of {tested[:12]}:"
            " its measurements would be attributed to a commit that does not hold it"
        )
    paths = tuple(scope.root / path for path in report["bench_paths"])
    return replace(scope, schema_paths=paths, bench_paths=paths)


def _points(path: str, schema: OpContract, bench: BenchReport) -> list[dict[str, Any]]:
    contract = ContractRegistry.default().get(schema.contract_id)
    codec = FastKeyCodec.from_contract(contract)
    kernel = schema.kernel
    kernel_ref = RunnableMetadata(
        build_type=kernel.language,
        contract_id=schema.contract_id,
        schema_name=schema.name,
        content_hash=kernel.content_hash,
    ).kernel_ref
    records = {str(r.workload): r for r in bench.records if r.schema_path == path}
    measured = bench.evaluations.get(path)
    points = []
    for workload in schema.workloads:
        key = str(WorkloadKey.from_workload(workload))
        record = records.get(key)
        if record is not None and record.kernel_hash != kernel.content_hash:
            raise ValueError(f"{path}: the report measured another kernel than the checkout holds")
        if measured is not None and (key not in measured or measured[key].scalars != workload.scalars):
            raise ValueError(
                f"{path}: the report measured {{{key}}} at other scalars than the checkout holds"
            )
        if record is not None and record.threshold is not None and record.admission is None:
            raise ValueError(f"{path}: the report's records carry no plan: validate again with this AKLR")
        any_size_axes = [name for name, axis in contract.axes.items() if axis.any_size]
        if record is not None and record.threshold is not None:
            if record.any_size_axes is None:
                raise ValueError(
                    f"{path}: the report's records carry no any_size_axes: validate again with this AKLR"
                )
            if list(record.any_size_axes) != any_size_axes:
                raise ValueError(
                    f"{path}: the report's any_size_axes {list(record.any_size_axes)} are not the contract's"
                    f" {any_size_axes}"
                )
        traced = codec.to_point(codec.to_fast_key(schema.point(workload.axes)))
        planned = (
            dict.fromkeys(_PLAN_FIELDS) if record is None else {f: getattr(record, f) for f in _PLAN_FIELDS}
        )
        planned["expected_threshold"] = planned.pop("threshold")
        points.append(
            {
                "schema_path": path,
                "contract_id": schema.contract_id,
                "kernel_hash": kernel.content_hash,
                "kernel_ref": kernel_ref,
                "workload_key": key,
                "scenario": contract.name_at(traced),
                "point": axes_text(traced.axes),
                "any_size_axes": any_size_axes,
                "scalars": dict(workload.scalars),
                **planned,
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
    bench = BenchReport(status="skipped")
    if bench_json is not None:
        bench = TypeAdapter(BenchReport).validate_python(bench_json)
    bench_paths = tuple(raw["bench_paths"])
    if bench.evaluations and bench.min_speedup is None:
        raise ValueError(
            "the report does not say which AKLR_MIN_SPEEDUP it planned with: validate again with this AKLR"
        )
    sparse = ValidationReport(
        head_sha=raw["head_sha"],
        base_sha=raw["base_sha"],
        platform=platform,
        schema_paths=tuple(raw.get("schema_paths", bench_paths)),
        bench_paths=bench_paths,
        validators=(bench,),
    ).measured_schemas(scope.root)
    target = DeviceTarget.from_names(platform.arch, platform.hardware)
    registry = ContractRegistry.default()
    overlay = out / OVERLAY_NAME
    shutil.rmtree(overlay, ignore_errors=True)
    overlay.mkdir(parents=True)
    points: list[dict[str, Any]] = []
    files: dict[str, str] = {}
    unread: dict[str, str] = {}
    unwritten: dict[str, str] = {}
    for path in bench_paths:
        try:
            schema = registry.parse_schema((scope.root / path).read_bytes(), path)
        except (OSError, ValueError) as error:
            unread[path] = f"the schema does not parse: {error}"
            continue
        if not schema.kernel.sources:
            continue
        planned = _points(path, schema, bench)
        measured = bench.evaluations.get(path)
        state = "SKIPPED" if path in bench.skipped_schemas else "NOT_MEASURED"
        if measured is not None:
            written = schema.with_measurements(measured)
            contract = registry.get(schema.contract_id)
            committed = contract.schema_errors(Path(path), schema)
            errors = [e for e in contract.schema_errors(Path(path), written) if e not in committed]
            if schema.kernel.targets != (target,):
                errors = [f"its kernel targets are not this device alone ({target})", *errors]
            if errors:
                state, unwritten[path] = "MEASURED_NOT_WRITTEN", "; ".join(errors)
            else:
                state = "MEASURED_UPDATED" if path in sparse else "MEASURED_UNCHANGED"
                text = written.schema_text()
                if not (overlay / path).resolve().is_relative_to(overlay.resolve()):
                    raise ValueError(f"{path} would be written outside {overlay}")
                (overlay / path).parent.mkdir(parents=True, exist_ok=True)
                (overlay / path).write_text(text, encoding="utf-8")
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
        "has_bench_paths": bool(bench_paths),
        "bench_paths": list(bench_paths),
        "platform": {"arch": platform.arch, "hardware": platform.hardware},
        "min_speedup": bench.min_speedup,
        "bars": dict(bench.bars),
        "bench_status": bench.status,
        "overlay_dir": OVERLAY_NAME,
        "overlay_files": files,
        "overlay_sha256": _digest(files),
        "points": points,
        "soft_admissions": list(bench.soft_admissions),
        "skipped_schemas": dict(bench.skipped_schemas),
        "unread_schemas": unread,
        "unwritten_schemas": unwritten,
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
