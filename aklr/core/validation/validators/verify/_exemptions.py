# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

import re
from typing import TYPE_CHECKING, ClassVar, Final

from aklr.core.validation.validators.verify._rules import conflict_text
from aklr.core.validation.validators.verify._verdict import Verdict

if TYPE_CHECKING:
    from aklr.core.validation.validators.verify._rules import IsaRule
    from aklr.core.validation.validators.verify._volta import VoltaRun

__all__ = ["ISA_EXEMPTIONS", "IsaExemption", "exempted"]

_WRITE_WRITE: Final = re.compile(r"MemoryConflict \{ kind: WriteWrite, ")


class IsaExemption:
    name: ClassVar[str]
    rule: ClassVar[str]
    reason: ClassVar[str]

    def covers_conflict(self, text: str, events: tuple[str, ...]) -> bool:
        return False

    def covers_stop(self, abort: str) -> bool:
        return False

    @staticmethod
    def one_instruction_writing(text: str, events: tuple[str, ...]) -> str:
        if _WRITE_WRITE.match(text) is None or len(events) != 2 or events[0] != events[1]:
            return ""
        return events[0]


class _DuplicateDmaLoad(IsaExemption):
    name = "duplicate_dma_load"
    rule = "lds_race"
    reason = "one DMA load issued more than once, assumed to load the same bytes (ptx_verifier#48)"

    def covers_conflict(self, text: str, events: tuple[str, ...]) -> bool:
        return (
            re.match(r"line \d+: buffer_load_\w+ .* lds$", self.one_instruction_writing(text, events))
            is not None
        )


class _DuplicateDsWrite(IsaExemption):
    name = "duplicate_ds_write"
    rule = "lds_race"
    reason = (
        "one ds_write several lanes or waves repeat to one word, assumed to store one value (ptx_verifier#41)"
    )

    _STORE: ClassVar[re.Pattern[str]] = re.compile(r"line \d+: ds_write(?:2(?:st64)?)?_b\d+(?:_d16_hi)? ")

    _STOP: ClassVar[re.Pattern[str]] = re.compile(
        r": LDS race at 0x[0-9a-f]+: wave \d+ lanes \d+ and \d+ both write it at instruction \d+,"
        r" in no specified order$"
    )

    def covers_conflict(self, text: str, events: tuple[str, ...]) -> bool:
        return self._STORE.match(self.one_instruction_writing(text, events)) is not None

    def covers_stop(self, abort: str) -> bool:
        return self._STOP.search(abort) is not None


ISA_EXEMPTIONS: Final[tuple[IsaExemption, ...]] = (_DuplicateDsWrite(), _DuplicateDmaLoad())


def exempted(rule: IsaRule, verdict: Verdict, run: VoltaRun | None) -> Verdict:
    exemptions = [e for e in ISA_EXEMPTIONS if e.rule == rule.name]
    if verdict.status != "rejected" or run is None or not exemptions:
        return verdict
    check = run.checks.get(getattr(rule, "check", ""))
    witnesses = check.witnesses if check is not None and check.status == "FAIL" else ()
    if check is not None and check.status == "FAIL" and not witnesses:
        return verdict
    names: list[str] = []
    for text, events, sources in witnesses:
        covering = next((e for e in exemptions if e.covers_conflict(text, events)), None)
        if covering is None:
            aborted = f"; the run aborted at {run.abort}" if run.abort else ""
            return Verdict(
                rule=rule.name, status="rejected", detail=conflict_text(text, events, sources) + aborted
            )
        names.append(covering.name)
    stop = rule.stopped(run)
    if stop:
        covering = next((e for e in exemptions if e.covers_stop(stop)), None)
        if covering is None:
            return Verdict(rule=rule.name, status="rejected", detail=stop)
        names.append(covering.name)
    witness = conflict_text(*witnesses[0]) if witnesses else ""
    if check is not None and check.omitted:
        return Verdict(
            rule=rule.name,
            status="unchecked",
            detail=f"undecided: volta omitted {check.omitted} more conflicts after {witness}",
        )
    exemption = ", ".join(dict.fromkeys(names))
    if run.incomplete:
        stopped = f"the run aborted at {run.abort}" if run.abort else run.incomplete
        detail = "; ".join(filter(None, [witness, stopped]))
        return Verdict(
            rule=rule.name,
            status="unchecked",
            detail=f"aborted, exempted by {exemption}: {detail}",
            exemption=exemption,
        )
    return Verdict(
        rule=rule.name, status="unchecked", detail=f"exempted by {exemption}: {witness}", exemption=exemption
    )
