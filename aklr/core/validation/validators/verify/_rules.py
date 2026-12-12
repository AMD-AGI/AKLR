# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

import re
from typing import TYPE_CHECKING, ClassVar, Final

from aklr.core.validation.validators.verify._verdict import Verdict

if TYPE_CHECKING:
    from aklr.core.validation.validators._extract._extraction import Extraction
    from aklr.core.validation.validators.verify._volta import VoltaCheck, VoltaRun

__all__ = ["ISA_RULES", "WAW_UNVERIFIED", "IsaRule", "conflict_text"]

_CONFLICT: Final = re.compile(
    r"MemoryConflict \{ kind: (\w+), location: ByteLocation \{ space: (\w+), addr: (\d+) \}"
)
_WRITE_WRITE: Final = re.compile(r"MemoryConflict \{ kind: WriteWrite, ")
_LANES_WRITE_ONE_WORD: Final = re.compile(
    r": LDS race at 0x[0-9a-f]+: wave \d+ lanes \d+ and \d+ both write it at instruction \d+, in no specified order$"
)
WAW_UNVERIFIED: Final = (
    "waw-unverified: volta cannot compare concurrent write values or read liveness (checked by sanitize)"
)


def conflict_text(text: str, events: tuple[str, ...], sources: tuple[str, ...]) -> str:
    conflict = _CONFLICT.match(text)
    if conflict is None or len(events) != 2:
        return text
    tags = [f" ({source})" if events[0] == events[1] else "" for source in sources]
    return (
        f"{conflict[1]} conflict at {conflict[2]} 0x{int(conflict[3]):x}"
        f" between `{events[0]}`{tags[0]} and `{events[1]}`{tags[1]}"
    )


class IsaRule:
    number: ClassVar[int]
    name: ClassVar[str]

    def judge(self, extraction: Extraction, run: VoltaRun | None) -> Verdict:
        if run is None:
            return self.concluded("unchecked", extraction.failure)
        if run.failure:
            return self.concluded("unchecked", run.failure)
        return self.verdict(run)

    def verdict(self, run: VoltaRun) -> Verdict:
        raise NotImplementedError

    def concluded(self, status: str, detail: str = "") -> Verdict:
        return Verdict(rule=self.name, status=status, detail=detail)


class _GraphRule(IsaRule):
    check: ClassVar[str]

    def verdict(self, run: VoltaRun) -> Verdict:
        check = run.checks.get(self.check)
        if check is None:
            raise RuntimeError(f"volta did not run its check of {self.check}")
        aborted = f"; the run aborted at {run.abort}" if run.abort else ""
        status, witness = "", ""
        if check.status == "FAIL":
            status, witness = self.rejection(check) if check.witnesses else ("rejected", "")
            witness = witness or f"volta failed {self.check} without a witness"
            if status == "rejected":
                return self.concluded(status, witness + aborted)
        stopped = self.stopped(run)
        if stopped:
            return self.concluded("rejected", stopped)
        if status:
            return self.concluded(status, witness + aborted)
        incomplete = self.incomplete(run)
        if incomplete:
            return self.concluded("unchecked", incomplete)
        if check.status == "UNKNOWN":
            reasons = "; ".join(text for text, _, _ in check.witnesses)
            return self.concluded("unchecked", f"unknown: {reasons}")
        return self.concluded("proved")

    def rejection(self, check: VoltaCheck) -> tuple[str, str]:
        raise NotImplementedError

    def stopped(self, run: VoltaRun) -> str:
        return ""

    def incomplete(self, run: VoltaRun) -> str:
        return run.incomplete


class _LdsRaceRule(_GraphRule):
    number = 1
    name = "lds_race"
    check = "memory-conflict freedom"

    def rejection(self, check: VoltaCheck) -> tuple[str, str]:
        read_write = next((w for w in check.witnesses if _WRITE_WRITE.match(w[0]) is None), None)
        if read_write is not None:
            return "rejected", conflict_text(*read_write)
        witness = conflict_text(*check.witnesses[0])
        if check.omitted:
            return "unchecked", f"undecided: volta omitted {check.omitted} more conflicts after {witness}"
        return "unchecked", f"{WAW_UNVERIFIED}: {witness}"

    def stopped(self, run: VoltaRun) -> str:
        if re.search(r": LDS race at ", run.abort) is None or _LANES_WRITE_ONE_WORD.search(run.abort):
            return ""
        return run.abort

    def incomplete(self, run: VoltaRun) -> str:
        if _LANES_WRITE_ONE_WORD.search(run.abort):
            return f"{WAW_UNVERIFIED}: the run aborted at {run.abort}"
        return run.incomplete


class _BarrierEpochRule(_GraphRule):
    number = 2
    name = "barrier_epoch"
    check = "barrier epochs (named barriers)"

    _VIOLATION: ClassVar[re.Pattern[str]] = re.compile(
        r"EpochViolation \{ barrier: SyncObjectId\((\d+)\), generation: GenerationId\((\d+)\),"
        r" next: GenerationId\((\d+)\)"
    )

    def rejection(self, check: VoltaCheck) -> tuple[str, str]:
        text, events, _ = check.witnesses[0]
        violation = self._VIOLATION.match(text)
        if violation is not None:
            text = (
                f"generation {violation[2]} of barrier {violation[1]}"
                f" is not separated from generation {violation[3]}"
            )
        return "rejected", text + (": " + ", ".join(f"`{e}`" for e in events) if events else "")

    def stopped(self, run: VoltaRun) -> str:
        return run.deadlock


class _AbortRule(IsaRule):
    def verdict(self, run: VoltaRun) -> Verdict:
        if run.abort and self.is_defect(run):
            return self.concluded("rejected", run.abort)
        if run.incomplete:
            return self.concluded("unchecked", run.incomplete)
        return self.concluded("proved")

    def is_defect(self, run: VoltaRun) -> bool:
        raise NotImplementedError


class _PendingReadRule(_AbortRule):
    number = 3
    name = "pending_read"

    def is_defect(self, run: VoltaRun) -> bool:
        return (
            re.search(r": (?:scalar|vector) register \S+ (?:in lane \d+ )?has a pending load$", run.abort)
            is not None
        )


class _LdsBoundsRule(_AbortRule):
    number = 4
    name = "lds_bounds"

    def is_defect(self, run: VoltaRun) -> bool:
        access = re.search(
            r": LDS access at 0x([0-9a-f]+) is misaligned or outside the (\d+)-byte allocation$", run.abort
        )
        if access is None:
            return False
        address = int(access[1], 16)
        return address % 4 == 0 or address >= int(access[2])


class _LdsUninitializedReadRule(IsaRule):
    number = 5
    name = "lds_uninitialized_read"

    def verdict(self, run: VoltaRun) -> Verdict:
        if re.search(r": LDS read at 0x[0-9a-f]+ of a word no wave has written$", run.abort):
            return self.concluded("unchecked", f"uninitialized-read: {run.abort}")
        if run.incomplete:
            return self.concluded("unchecked", run.incomplete)
        return self.concluded("proved")


class _GlobalBoundsRule(_AbortRule):
    number = 6
    name = "global_bounds"

    def is_defect(self, run: VoltaRun) -> bool:
        access = re.search(
            r": 4-byte (read|write) at 0x([0-9a-f]+) is not an element of an (?:input|output) array$",
            run.abort,
        )
        if access is None:
            return False
        address = int(access[2], 16)
        return run.is_past_an_array(address) or (
            access[1] == "write" and run.overruns_a_half_word_output(address)
        )


ISA_RULES: Final[tuple[IsaRule, ...]] = (
    _LdsRaceRule(),
    _BarrierEpochRule(),
    _PendingReadRule(),
    _LdsBoundsRule(),
    _LdsUninitializedReadRule(),
    _GlobalBoundsRule(),
)
