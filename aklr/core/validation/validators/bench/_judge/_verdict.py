###############################################################################
# SPDX-License-Identifier: MIT
#
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################


from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from aklr.core.common.frozen_model import frozen_dataclass
from aklr.core.contract.registry import ContractRegistry
from aklr.core.contract.spec import WorkloadSpec
from aklr.core.validation.validators.bench._measure._profile import MeasurementProfile
from aklr.core.validation.validators.bench._measure._result import Comparison, WorkloadResult
from aklr.core.validation.validators.bench._plan._opponent import Unopposed
from aklr.core.validation.validators.bench._plan._plan import SchemaPlan, WorkloadPlan
from aklr.core.validation.validators.bench._plan._threshold import Threshold
from aklr.core.validation.validators.report._finding import Finding, FindingCode, Outcome
from aklr.core.validation.validators.workload_key import WorkloadKey

__all__ = ["SchemaVerdict", "TraceTrial", "WorkloadJudgement", "WorkloadRecord"]


@frozen_dataclass
class TraceTrial:
    call: dict[str, Any]
    ratio: float | None


@frozen_dataclass
class WorkloadRecord:
    schema_path: str
    workload: WorkloadKey
    verdict: str
    is_demoted: bool
    versus: str
    versus_name: str
    threshold: str | None
    comparison: Comparison | None
    kernel_hash: str
    trace_trials: tuple[TraceTrial, ...] = ()
    admission: str | None = None
    is_released: bool | None = None
    defends: bool | None = None
    holds: bool | None = None
    any_size_axes: tuple[str, ...] | None = None

    def inputs_cell(self) -> str:
        if not self.trace_trials:
            return "drawn"
        each = " ".join("-" if t.ratio is None else f"{t.ratio:.2f}" for t in self.trace_trials)
        return f"trace x{len(self.trace_trials)}: {each}"


class WorkloadJudgement:
    def __init__(
        self, plan: WorkloadPlan, comparison: Comparison | None, findings: tuple[Finding, ...]
    ) -> None:
        self.plan = plan
        self.comparison = comparison
        self.findings = findings

    @classmethod
    def judge(
        cls, schema_path: str, plan: WorkloadPlan, result: WorkloadResult, profile: MeasurementProfile
    ) -> WorkloadJudgement:
        findings = list(result.findings)
        threshold = plan.threshold
        opponent = plan.opponent
        comparison = result.comparison(profile)
        n_candidate, n_opponent = len(result.candidate_ms), len(result.opponent_ms)
        if not findings and (
            n_candidate != n_opponent or (comparison is None) != isinstance(opponent, Unopposed)
        ):
            detail = (
                f"its task timed the Candidate {n_candidate} times and its opponent {n_opponent} times,"
                f" planned against {opponent.label}"
            )
            findings.append(
                Finding(
                    code=FindingCode.PLATFORM_FAULT, schema_path=schema_path, workload=plan.key, detail=detail
                )
            )
            comparison = None
        elif comparison is not None and not threshold.passes(comparison.ratio):
            detail = (
                f"ratio {comparison.ratio:.3f} over the {opponent.label} {opponent.name}"
                f" does not clear {threshold}"
            )
            findings.append(
                Finding(
                    code=threshold.failing_code, schema_path=schema_path, workload=plan.key, detail=detail
                )
            )
        return cls(plan, comparison, tuple(findings))

    @property
    def outcomes(self) -> set[Outcome]:
        return {FindingCode(f.code).outcome for f in self.findings}

    @property
    def is_accurate(self) -> bool:
        return Outcome.ACCURACY_FAILED not in self.outcomes

    @property
    def is_measured(self) -> bool:
        return Outcome.NOT_MEASURED not in self.outcomes

    @property
    def verdict(self) -> str:
        return self.findings[0].code if self.findings else "passed"

    @property
    def is_demoted(self) -> bool:
        return bool(self.findings) and FindingCode(self.findings[0].code).is_demotion

    def is_admitting(self, admission: Threshold | None = None) -> bool:
        return (
            self.is_measured
            and self.is_accurate
            and self.plan.opponent.admits(self.comparison, admission or self.plan.admission)
        )

    def evaluation(self, workload: WorkloadSpec) -> WorkloadSpec:
        if not self.is_accurate:
            return workload.model_copy(update={"accuracy": "failed", "speedup": None, "microseconds": None})
        opponent = self.plan.opponent
        speedup = opponent.baseline_speedup(self.comparison)
        if speedup is None:
            speedup = 1.0 if self.comparison is None else self.comparison.speedup
        microseconds = opponent.kernel_microseconds(self.comparison)
        return workload.model_copy(
            update={"accuracy": "passed", "speedup": speedup, "microseconds": microseconds}
        )

    def record(
        self, schema_path: str, kernel_hash: str, any_size_axes: tuple[str, ...] | None = None
    ) -> WorkloadRecord:
        calls, c = self.plan.trace_calls, self.comparison
        is_opposed = not isinstance(self.plan.opponent, Unopposed)
        ratios: list[float | None] = [None] * len(calls)
        if c is not None and len(c.candidate_ms) == len(calls):
            ratios = [round(o / k, 3) for k, o in zip(c.candidate_ms, c.opponent_ms, strict=True)]
        return WorkloadRecord(
            schema_path=schema_path,
            workload=self.plan.key,
            verdict=self.verdict,
            is_demoted=self.is_demoted,
            versus=self.plan.opponent.label,
            versus_name=self.plan.opponent.name,
            threshold=self.plan.threshold if is_opposed else None,
            comparison=self.comparison,
            kernel_hash=kernel_hash,
            trace_trials=tuple(TraceTrial(call, r) for call, r in zip(calls, ratios, strict=True)),
            admission=self.plan.admission if is_opposed else None,
            is_released=self.plan.is_released if is_opposed else None,
            defends=self.plan.defends if is_opposed else None,
            holds=self.plan.holds if is_opposed else None,
            any_size_axes=any_size_axes,
        )


@frozen_dataclass
class SchemaVerdict:
    path: str
    findings: tuple[Finding, ...]
    demotions: tuple[Finding, ...]
    records: tuple[WorkloadRecord, ...]
    evaluations: dict[str, WorkloadSpec] | None
    skipped: str | None = None
    is_soft_admitted: bool = False

    @classmethod
    def judge(
        cls,
        plan: SchemaPlan,
        results: Sequence[WorkloadResult],
        profile: MeasurementProfile,
    ) -> SchemaVerdict:
        by_key = {str(r.key): r for r in results}
        judgements = [
            WorkloadJudgement.judge(
                plan.path,
                workload,
                by_key.get(str(workload.key))
                or WorkloadResult.failed(
                    plan.path, workload.key, FindingCode.PLATFORM_FAULT, "its task returned no result"
                ),
                profile,
            )
            for workload in plan.workloads
        ]
        findings = [f for j in judgements for f in j.findings]
        demotions = [f for f in findings if plan.is_timed and FindingCode(f.code).is_demotion]
        deciding = [*plan.findings, *(f for f in findings if f not in demotions)]
        is_admitted = any(j.is_admitting() for j in judgements)
        is_soft_admitted = (
            plan.is_timed
            and plan.skipped is None
            and not deciding
            and is_admitted
            and not any(j.is_admitting(Threshold.HARD_ENTRY) for j in judgements)
        )
        if plan.is_timed and plan.skipped is None and not deciding and not is_admitted:
            soft = Threshold.SOFT_ENTRY
            detail = (
                f"no workload passed accuracy and cleared Hard Entry ({Threshold.HARD_ENTRY.bar}),"
                f" or Soft Entry ({soft.bar}) where the base holds this kernel"
            )
            deciding.append(
                Finding(
                    code=FindingCode.NO_QUALIFYING_WORKLOAD,
                    schema_path=plan.path,
                    workload=None,
                    detail=detail,
                )
            )
        is_written = (
            plan.is_timed
            and plan.skipped is None
            and all(j.is_measured for j in judgements)
            and all(f.code == FindingCode.NO_QUALIFYING_WORKLOAD for f in deciding)
        )
        schema = plan.schema
        kernel_hash = "" if schema is None else schema.kernel.content_hash
        any_size_axes = None
        if schema is not None:
            axes = ContractRegistry.default().get(schema.contract_id).axes
            any_size_axes = tuple(name for name, axis in axes.items() if axis.any_size)
        workloads = {str(WorkloadKey.from_workload(w)): w for w in (schema.workloads if schema else ())}
        return cls(
            path=plan.path,
            findings=tuple(deciding),
            demotions=tuple(demotions),
            records=tuple(j.record(plan.path, kernel_hash, any_size_axes) for j in judgements),
            evaluations=(
                {str(j.plan.key): j.evaluation(workloads[str(j.plan.key)]) for j in judgements}
                if is_written
                else None
            ),
            skipped=plan.skipped,
            is_soft_admitted=is_soft_admitted,
        )
