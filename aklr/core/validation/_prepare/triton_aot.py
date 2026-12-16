# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

import shutil
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    from aklr.core.contract.op import OpContract
    from aklr.core.platform.device import DeviceTarget
    from aklr.core.validation.validators._extract import Extraction

__all__ = ["compile_triton_candidates"]

NOT_STARTED = "the time budget ran out first"


def compile_triton_candidates(
    root: Path, schemas: dict[str, OpContract], target: DeviceTarget, *, workers: int, deadline: float
) -> list[dict[str, Any]]:
    from aklr.core.validation.validators._extract import Extraction, ExtractionSession, IsaExtractor

    triton = {
        path: schema
        for path, schema in schemas.items()
        if schema.kernel is not None and schema.kernel.language == "triton" and schema.kernel.sources
    }
    extracted_for = {path: IsaExtractor.target(schema.kernel) for path, schema in triton.items()}
    unsupported = [
        {
            "schema": path,
            "status": "unsupported",
            "reason": f"extraction compiles it for {extracted_for[path]}, not for {target}",
        }
        for path in triton
        if extracted_for[path] is None or extracted_for[path].arch != target.arch
    ]
    compiled = {path: triton[path] for path in triton.keys() - {result["schema"] for result in unsupported}}

    def extract(
        root: Path, path: str, schema: OpContract, directory: Path, first: int, count: int, device: str | None
    ) -> list[Extraction]:
        if time.monotonic() >= deadline:
            workloads = schema.workloads[first : first + count]
            return [
                Extraction(schema_path=path, axes=w.axes, arch=target.arch, failure=NOT_STARTED)
                for w in workloads
            ]
        extractions = Extraction.of_schema(root, path, schema, directory, first, count, device)
        shutil.rmtree(directory, ignore_errors=True)
        return extractions

    with ExtractionSession.shared() as session:
        extractions = session.judged(root, compiled, extract, (), workers, lambda extraction: extraction)
    return unsupported + [schema_result(path, schema, extractions) for path, schema in compiled.items()]


def schema_result(path: str, schema: OpContract, extractions: tuple[Extraction, ...]) -> dict[str, Any]:
    failures = {
        e.failure: None
        for e in extractions
        if e.schema_path == path and e.failure and not e.failure.startswith("launch: ")
    }
    failed = {str(e.axes) for e in extractions if e.schema_path == path and e.failure in failures}
    total = len(schema.workloads)
    if not failed:
        status = "compiled"
    elif len(failed) < total:
        status = "partial"
    elif list(failures) == [NOT_STARTED]:
        status = "not_started"
    else:
        status = "failed"
    result = {
        "schema": path,
        "status": status,
        "calls": {"total": total, "ok": total - len(failed), "failed": len(failed)},
    }
    if failures:
        result["reason"] = "; ".join(failures)
    return result
