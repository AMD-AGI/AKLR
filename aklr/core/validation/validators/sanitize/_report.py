# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Final, get_args

from pydantic import Field

from aklr.core.common.frozen_model import frozen_dataclass
from aklr.core.validation.validators.report._markdown import (
    Paragraph,
    Table,
    detail_text,
    escape,
    schema_short_name,
)
from aklr.core.validation.validators.sanitize._verdict import SanitizeIssue, SanitizeStatus
from aklr.core.validation.validators.validator import ValidatorReport
from aklr.core.validation.validators.workload_key import WorkloadKey

if TYPE_CHECKING:
    from aklr.core.validation.validators.report._markdown import Block

__all__ = ["SanitizeRecord", "SanitizeReport"]

_SCOPES: Final = {"code_object": "code objects", "launch": "launches"}


@frozen_dataclass
class SanitizeRecord:
    tool: str
    schema_path: str
    workload: WorkloadKey | None
    kernel: str | None
    status: SanitizeStatus
    detail: str = ""
    issues: tuple[SanitizeIssue, ...] = ()

    @property
    def reason(self) -> str:
        return self.detail.partition(":")[0]

    def by_category(self) -> list[tuple[str, str]]:
        grouped: dict[str, list[str]] = {}
        for issue in self.issues:
            grouped.setdefault(issue.category, []).append(issue.summary)
        return [
            (category, found[0] + (f" (and {len(found) - 1} more)" if len(found) > 1 else ""))
            for category, found in grouped.items()
        ]


@frozen_dataclass
class SanitizeReport(ValidatorReport, name="sanitize"):
    records: tuple[SanitizeRecord, ...] = ()
    emulated_workloads: int = 0
    tools: dict[str, str] = Field(default_factory=dict)
    granularities: dict[str, str] = Field(default_factory=dict)

    def console_lines(self) -> list[str]:
        lines = super().console_lines()
        counts = Counter(record.status for record in self.records)
        if counts:
            lines.insert(1, "  " + ", ".join(f"{s} {counts[s]}" for s in get_args(SanitizeStatus)))
            lines.append(f"  extraction used rocJITsu for {self.emulated_workloads} workloads")
        return lines

    def record_blocks(self) -> list[Block]:
        if not self.records:
            return []
        statuses = get_args(SanitizeStatus)
        by_tool = Counter((record.tool, record.status) for record in self.records)
        tools = dict.fromkeys([*self.tools, *(record.tool for record in self.records)])
        blocks: list[Block] = [
            Paragraph("; ".join(f"{name}: {escape(tool)}" for name, tool in self.tools.items())),
            Table(
                ("tool", "scope", *statuses),
                tuple(
                    (
                        escape(tool),
                        _SCOPES.get(self.granularities.get(tool, ""), "-"),
                        *(str(by_tool[tool, status]) for status in statuses),
                    )
                    for tool in tools
                ),
            ),
        ]
        unchecked = Counter((r.tool, r.reason) for r in self.records if r.status == "unchecked")
        if unchecked:
            rows = tuple(
                (escape(tool), escape(reason), str(n)) for (tool, reason), n in unchecked.most_common()
            )
            blocks += [
                Paragraph("unchecked, neither passed nor failed:"),
                Table(("tool", "why", "count"), rows),
            ]
        rejected_rows = tuple(
            (
                schema_short_name(r.schema_path),
                escape(str(r.workload) if r.workload is not None else "-"),
                escape(r.kernel or "-"),
                escape(r.tool),
                escape(category),
                detail_text(summary),
            )
            for r in self.records
            if r.status == "rejected"
            for category, summary in r.by_category() or [("-", r.detail)]
        )
        if rejected_rows:
            blocks.append(
                Table(("schema", "workload", "kernel", "tool", "category", "detail"), rejected_rows)
            )
        return blocks
