###############################################################################
# SPDX-License-Identifier: MIT
#
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################


from __future__ import annotations

import statistics
from collections.abc import Sequence

from pydantic import Field

from aklr.core.common.frozen_model import frozen_dataclass
from aklr.core.contract.spec import WorkloadSpec
from aklr.core.validation.validators.bench._judge._verdict import SchemaVerdict, WorkloadRecord
from aklr.core.validation.validators.bench._measure._profile import MeasurementProfile
from aklr.core.validation.validators.bench._plan._threshold import Threshold
from aklr.core.validation.validators.report._finding import Finding
from aklr.core.validation.validators.report._markdown import (
    Block,
    BulletList,
    Heading,
    Paragraph,
    Table,
    escape,
    schema_short_name,
)
from aklr.core.validation.validators.validator import ValidatorReport

__all__ = ["BenchReport"]


@frozen_dataclass
class BenchReport(ValidatorReport, name="bench"):
    records: tuple[WorkloadRecord, ...] = ()
    demotions: tuple[Finding, ...] = ()
    profile: MeasurementProfile = Field(default_factory=MeasurementProfile)
    protocol: str = ""
    bars: dict[str, float] = Field(default_factory=lambda: {t.value: t.bar for t in Threshold})
    evaluations: dict[str, dict[str, WorkloadSpec]] = Field(default_factory=dict)
    skipped_schemas: dict[str, str] = Field(default_factory=dict)
    unavailable_baselines: dict[str, str] = Field(default_factory=dict)

    @classmethod
    def from_verdicts(cls, verdicts: Sequence[SchemaVerdict], profile: MeasurementProfile) -> BenchReport:
        return cls.from_findings(
            [f for v in verdicts for f in v.findings],
            records=tuple(r for v in verdicts for r in v.records),
            demotions=tuple(f for v in verdicts for f in v.demotions),
            profile=profile,
            protocol=profile.digest,
            evaluations={v.path: v.evaluations for v in verdicts if v.evaluations is not None},
            skipped_schemas={v.path: v.skipped for v in verdicts if v.skipped is not None},
            unavailable_baselines={
                v.path: v.unavailable_baseline for v in verdicts if v.unavailable_baseline is not None
            },
        )

    def console_lines(self) -> list[str]:
        lines = super().console_lines()
        if self.status != "skipped":
            lines.append(f"workloads: {len(self.records)}, demoted: {len(self.demotions)}")
        if self.skipped_schemas:
            lines.append(f"{len(self.skipped_schemas)} schemas skipped: kernel.requires")
        if self.unavailable_baselines:
            lines.append(
                f"{len(self.unavailable_baselines)} schemas checked, not timed: baseline unavailable"
            )
        return lines

    def record_blocks(self) -> list[Block]:
        p = self.profile
        rows = []
        for r in self.records:
            c = r.comparison
            rows.append(
                (
                    escape(schema_short_name(r.schema_path)),
                    escape(str(r.workload)) or "-",
                    escape(r.verdict) + (" (demoted)" if r.is_demoted else ""),
                    escape(r.versus if c is None else f"{r.versus} {r.versus_name}"),
                    "-" if c is None else f"{c.ratio:.3f}",
                    "-" if c is None else f"{c.speedup:.3f}",
                    "-" if c is None else f"{statistics.median(c.candidate_ms):.4f}",
                    "-" if c is None else f"{statistics.median(c.opponent_ms):.4f}",
                )
            )
        profile = (
            f"protocol {self.protocol}: {p.num_trials} trials, each checked, then timed once per participant"
            f" in a {p.graph_budget_ms:g} ms graph; the ratio is their geometric mean;"
            f" Entry {self.bars[Threshold.ENTRY]}, Retain {self.bars[Threshold.RETAIN]}"
        )
        blocks: list[Block] = [
            Paragraph(escape(profile)),
            Table(
                (
                    "schema",
                    "workload",
                    "verdict",
                    "versus",
                    "ratio",
                    "speedup",
                    "candidate ms",
                    "opponent ms",
                ),
                tuple(rows),
            ),
        ]
        if self.demotions:
            blocks += [Heading(4, "Demotions"), BulletList(tuple(f.markdown_item() for f in self.demotions))]
        if self.skipped_schemas:
            skipped = tuple(f"`{path}`: {escape(why)}" for path, why in self.skipped_schemas.items())
            blocks += [Heading(4, "Skipped (kernel.requires)"), BulletList(skipped)]
        if self.unavailable_baselines:
            untimed = tuple(f"`{path}`: {escape(why)}" for path, why in self.unavailable_baselines.items())
            blocks += [Heading(4, "Checked, not timed (baseline unavailable)"), BulletList(untimed)]
        return blocks
