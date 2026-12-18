# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

import itertools
import os
import re
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

from aklr.core.contract.spec import axes_text
from aklr.core.validation.validators._extract import Extraction, ExtractionSession
from aklr.core.validation.validators.report._finding import Finding, FindingCode
from aklr.core.validation.validators.sanitize._report import SanitizeRecord, SanitizeReport
from aklr.core.validation.validators.sanitize._rocjitsu import ROCJITSU_SECONDS
from aklr.core.validation.validators.sanitize._sanitizer import Sanitizer, file_digest
from aklr.core.validation.validators.sanitize._verdict import SanitizeCheckResult
from aklr.core.validation.validators.sanitize._waitcheck import WAITCHECK_SECONDS
from aklr.core.validation.validators.validator import Validator
from aklr.core.validation.validators.workload_key import WorkloadKey

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Sequence

    from aklr.core.validation.report import PlatformRecord
    from aklr.core.validation.validators.validation_scope import ValidationScope

__all__ = ["SanitizeValidator"]


class SanitizeValidator(Validator, name="sanitize"):
    def __init__(
        self,
        devices: Sequence[int] = (),
        *,
        n_workers: int | None = None,
        extractor: Callable[..., list[Extraction]] = Extraction.of_schema,
        sanitizers: Sequence[Sanitizer] | None = None,
        rocjitsu_seconds: float = ROCJITSU_SECONDS,
        rocjitsu_max_concurrent: int | None = None,
        waitcheck_seconds: float = WAITCHECK_SECONDS,
    ) -> None:
        self._devices = tuple(devices)
        self._n_workers = n_workers or min(96, os.cpu_count() or 1)
        self._extractor = extractor
        options: dict[str, Any] = {
            "rocjitsu_seconds": rocjitsu_seconds,
            "rocjitsu_max_concurrent": rocjitsu_max_concurrent,
            "waitcheck_seconds": waitcheck_seconds,
        }
        if sanitizers is None:
            sanitizers = [Sanitizer.resolve(name).configured(options) for name in Sanitizer.names()]
        self._sanitizers = tuple(sanitizers)
        self.requires_capsules = any(tool.granularity == "launch" for tool in self._sanitizers)
        names = [sanitizer.name for sanitizer in self._sanitizers]
        if len(set(names)) != len(names):
            raise ValueError(f"two sanitizers share a name: {', '.join(names)}")

    def run(self, scope: ValidationScope, platform: PlatformRecord) -> SanitizeReport:
        schemas, invalid = ExtractionSession.kernel_schemas(scope)
        ordinals = itertools.count()
        lock = threading.Lock()
        checks: dict[Hashable, Future[SanitizeCheckResult]] = {}
        emulated = set()
        with (
            ExtractionSession.joined(replay=self.requires_capsules) as session,
            ThreadPoolExecutor(self._n_workers) as checkers,
        ):
            directory = session.directory / self.name
            for sanitizer in self._sanitizers:
                sanitizer.prepare(directory / sanitizer.name)
            self.progress.write(
                f"extracting and sanitizing {len(schemas)} schemas with"
                f" {', '.join(s.name for s in self._sanitizers)}, {self._n_workers} at a time,"
                f" in {session.directory}"
            )

            def planned(extraction: Extraction) -> list[tuple[Hashable, SanitizeRecord]]:
                if extraction.emulated:
                    with lock:
                        emulated.add((extraction.schema_path, axes_text(extraction.axes)))
                ordinal = next(ordinals)
                where = (
                    session.schema_directory(extraction.schema_path)
                    + "/"
                    + re.sub(r"[^\w=,.-]", "_", axes_text(extraction.axes))
                    + f"/{extraction.kernel}-{ordinal}"
                )
                plan = []
                for sanitizer in self._sanitizers:
                    key: Hashable = (sanitizer.name, ordinal)
                    record = SanitizeRecord(
                        tool=sanitizer.name,
                        schema_path=extraction.schema_path,
                        workload=WorkloadKey(axes=extraction.axes),
                        kernel=extraction.kernel,
                        status="unchecked",
                    )
                    has_object = (
                        sanitizer.granularity == "code_object" and extraction.code_object_path is not None
                    )
                    if extraction.failure and not has_object:
                        future: Future[SanitizeCheckResult] = Future()
                        future.set_result(SanitizeCheckResult(status="unchecked", detail=extraction.failure))
                        with lock:
                            checks[key] = future
                        plan.append((key, record))
                        continue
                    if has_object:
                        try:
                            digest = file_digest(extraction.code_object_path)
                        except OSError:
                            digest = None
                        if digest is not None:
                            key = (
                                sanitizer.name,
                                extraction.schema_path,
                                digest,
                                extraction.arch,
                                extraction.kernel,
                            )
                            record = SanitizeRecord(
                                tool=sanitizer.name,
                                schema_path=extraction.schema_path,
                                workload=None,
                                kernel=extraction.kernel,
                                status="unchecked",
                            )
                    with lock:
                        if key not in checks:
                            checks[key] = checkers.submit(
                                sanitizer.check, extraction, directory / sanitizer.name / where
                            )
                    plan.append((key, record))
                return plan

            plans = session.judged(
                scope.root, schemas, self._extractor, self._devices, self._n_workers, planned
            )
            records = []
            for key, record in dict(item for plan in plans for item in plan).items():
                result = checks[key].result()
                records.append(
                    SanitizeRecord(
                        tool=record.tool,
                        schema_path=record.schema_path,
                        workload=record.workload,
                        kernel=record.kernel,
                        status=result.status,
                        detail=result.detail,
                        issues=result.issues,
                    )
                )
        findings = invalid + [
            Finding(
                code=FindingCode.SANITIZE_REJECTED,
                schema_path=record.schema_path,
                workload=record.workload,
                detail=f"{record.tool} {category} {record.kernel}: {summary}",
            )
            for record in records
            if record.status == "rejected"
            for category, summary in record.by_category() or [("rejected", record.detail)]
        ]
        return SanitizeReport.from_findings(
            findings,
            records=tuple(records),
            emulated_workloads=len(emulated),
            tools={sanitizer.name: sanitizer.description for sanitizer in self._sanitizers},
            granularities={sanitizer.name: sanitizer.granularity for sanitizer in self._sanitizers},
        )
