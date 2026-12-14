# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

import itertools
import os
import re
from typing import TYPE_CHECKING

from aklr.core.contract.spec import axes_text
from aklr.core.validation.validators._extract import Extraction, ExtractionSession
from aklr.core.validation.validators.report._finding import Finding, FindingCode
from aklr.core.validation.validators.validator import Validator
from aklr.core.validation.validators.verify._report import PathRecord, VerifyReport
from aklr.core.validation.validators.verify._rules import ISA_RULES
from aklr.core.validation.validators.verify._volta import Volta
from aklr.core.validation.validators.workload_key import WorkloadKey

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from aklr.core.validation.report import PlatformRecord
    from aklr.core.validation.validators.validation_scope import ValidationScope

__all__ = ["VerifyValidator"]


class VerifyValidator(Validator, name="verify"):
    def __init__(
        self,
        devices: Sequence[int] = (),
        *,
        n_workers: int | None = None,
        extractor: Callable[..., list[Extraction]] = Extraction.of_schema,
    ) -> None:
        self._devices = tuple(devices)
        self._n_workers = n_workers or min(96, os.cpu_count() or 1)
        self._extractor = extractor

    def run(self, scope: ValidationScope, platform: PlatformRecord) -> VerifyReport:
        schemas, invalid = ExtractionSession.kernel_schemas(scope)
        volta = Volta()
        ordinals = itertools.count()
        with ExtractionSession.joined() as session:
            directory = session.directory / self.name
            self.progress.write(
                f"extracting and judging {len(schemas)} schemas, {self._n_workers} at a time, in {session.directory}"
            )

            def judged(extraction: Extraction) -> PathRecord:
                where = (
                    directory
                    / session.schema_directory(extraction.schema_path)
                    / re.sub(r"[^\w=,.-]", "_", axes_text(extraction.axes))
                )
                run = None
                if extraction.isa_path is not None and extraction.launch is not None:
                    run = volta.run(extraction, where / f"{extraction.kernel}-{next(ordinals)}")
                return PathRecord(
                    schema_path=extraction.schema_path,
                    workload=WorkloadKey(axes=extraction.axes),
                    kernel=extraction.kernel,
                    verdicts=tuple(rule.judge(extraction, run) for rule in ISA_RULES),
                )

            records = session.judged(
                scope.root, schemas, self._extractor, self._devices, self._n_workers, judged
            )
        numbers = {rule.name: rule.number for rule in ISA_RULES}
        findings = invalid + [
            Finding(
                code=FindingCode.ISA_REJECTED,
                schema_path=record.schema_path,
                workload=record.workload,
                detail=f"VR{numbers[v.rule]} {v.rule} {record.kernel}: {v.detail}",
            )
            for record in records
            for v in record.verdicts
            if v.status == "rejected"
        ]
        return VerifyReport.from_findings(
            findings, path_records=records, rules=numbers, tools={"volta": volta.description}
        )
