# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The engine's ``IterationLoop``, stopped and recorded as forge-loop's campaign is.

Import it only after ``kernelforge.utils.loop`` has set the environment: the engine's bench module reads its timeout when
it is imported.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from kernel_agents.loop.runner import IterationLoop, IterationResult

from kernelforge.utils.campaign import Campaign
from kernelforge.utils.gpu import STOPPED_WAITING
from kernelforge.utils.tlx_rule import TlxRule


def window_gain(rounds: list[dict], session_starts: list[float], start_score: float | None, hours: float):
    """What the rounds that timed a candidate raised the best score by over the latest ``hours`` of their own time,
    as a fraction; None until they add up to that long, or with no score before them to measure the gain from (the
    start's benchmark failed and nothing was kept before). Only time after card acquisition counts. Fall back to
    timestamps for old records. A round that timed no candidate adds nothing."""
    spans, previous = [], 0.0
    for entry in rounds:
        began = max([previous, *(start for start in session_starts if start <= entry["time"])])
        spans.append(entry.get("active_seconds", entry["time"] - began))
        previous = entry["time"]
    covered = 0.0
    for index in reversed(range(len(rounds))):
        if rounds[index].get("mean_case_speedup") is None:
            continue
        covered += spans[index]
        if covered >= hours * 3600:
            kept = [entry["mean_case_speedup"] for entry in rounds if entry.get("kept")]
            before = [entry["mean_case_speedup"] for entry in rounds[:index] if entry.get("kept")]
            now, then = (kept or [start_score])[-1], (before or [start_score])[-1]
            return now / then - 1.0 if now and then else None
    return None


class AklrIterationLoop(IterationLoop):
    """Stops at ``.stop``, the deadline, ``--max-rounds`` or, with ``--early-stop``, a run of rounds that kept
    nothing; numbers rounds across sessions; tells the driver adapter the kernel kept so far; records each round."""

    def __init__(self, *args, campaign: Campaign, offset: int, settings, agent, **kwargs):
        super().__init__(*args, **kwargs)
        self.campaign = campaign
        self.offset = offset
        self.settings = settings
        self.agent = agent
        self.deadline = time.time() + settings.max_hours * 3600
        self.round_starts: list[float] = []
        self.round_ends: list[float] = []
        self._round_start: float | None = None
        self.stop_reason = ""
        # Read once, so a tlx task that the rule cannot check stops before the agent's first round.
        self.tlx_rule = TlxRule(Path(self.ic.kernel_file)) if self.ic.backend == "tlx" else None
        if self.tlx_rule:
            print(
                f"[tlx-rule] active for {self.tlx_rule.entry} ({self.tlx_rule.origin}): a round is kept only when "
                "the entry launches a kernel that calls a TLX op and calls no library compute"
            )

    def round_number(self, local: int) -> int:
        return self.offset + local

    def start_work(self) -> bool:
        """Check the remaining budget again after a card wait, before starting the active clock."""
        if time.time() >= self.deadline or self._next_round_ends_late():
            self.stop_reason = "budget_exhausted"
            return False
        self._round_start = time.time()
        return True

    def _is_budget_exhausted(self) -> bool:
        rounds = self.campaign.rounds()
        if (self.campaign.workspace / ".stop").exists():
            self.stop_reason = "stopped"
        elif self.settings.max_rounds and len(rounds) >= self.settings.max_rounds:
            self.stop_reason = "max_rounds"
        elif time.time() >= self.deadline or self._next_round_ends_late():
            self.stop_reason = "budget_exhausted"
        elif self.settings.early_stop and self._flat(rounds):
            self.stop_reason = "plateaued"
        return bool(self.stop_reason)

    def _next_round_ends_late(self) -> bool:
        """Whether a round started now would end past the deadline, judged by this session's median round: a round
        is not started that the deadline would cut off."""
        spans = sorted(end - start for start, end in zip(self.round_starts, self.round_ends))
        return bool(spans) and time.time() + spans[len(spans) // 2] > self.deadline

    def _flat(self, rounds: list[dict]) -> bool:
        record = self.campaign.load()
        gain = window_gain(
            rounds,
            [session["started"] for session in record["sessions"]],
            record.get("start_speedup"),
            self.settings.early_stop_window_hours,
        )
        return gain is not None and gain < self.settings.early_stop_min_gain

    def _is_plateaued(self) -> bool:
        return False

    def _timing_verdict(self, commit: str) -> str:
        """What the driver adapter said of a candidate it timed: its paired verdict, or why its timing failed."""
        for record in reversed(self.campaign.benches()):
            if record.get("head") == commit:
                if "error" in record:
                    return f"the timing failed: {record['error']}"
                return record.get("paired", "")
        return ""

    async def run_one_iteration(self, iteration: int):
        os.environ["AKLR_FORGE_INCUMBENT"] = self._last_kept_commit or ""
        os.environ["AKLR_FORGE_INCUMBENT_MS"] = repr(self.best_wall_ms) if self.best_wall_ms else ""
        # The engine's no-agent path measures the starting kernel here too, with no changed file: a tlx task may start
        # from a kernel without TLX, such as the built-in torch GEMM, so only a candidate is checked.
        if self.tlx_rule and self._candidate_changed_files:
            # A static check: a candidate that breaks the rule is never validated or timed, so it cannot be kept.
            violation = self.tlx_rule.violation()
            print(f"  [tlx-rule] {'REJECT: ' + violation if violation else 'PASS'}")
            if violation:
                self._gate_feedback = violation
                return IterationResult(
                    iteration=iteration,
                    duration_sec=0.0,
                    validation_passed=False,
                    validation_summary=violation,
                )
        return await super().run_one_iteration(iteration)

    def _append_result(self, result) -> None:
        if result.admission_status == STOPPED_WAITING:
            self._round_start = None
            return
        ended = time.time()
        self.round_starts.append(self._round_start if self._round_start is not None else ended)
        self.round_ends.append(ended)
        self._round_start = None
        if not result.validation_passed:
            failed = next(
                (
                    line.strip()
                    for line in (result.validation_summary or "").splitlines()
                    if ": FAIL" in line and not line.strip().startswith("Verdict:")
                ),
                "",
            )
            if failed:
                result.revert_reason = f"validation failed: {failed}"
        if result.commit_hash and result.validation_passed and not result.kept:
            result.revert_reason = self._timing_verdict(result.commit_hash) or result.revert_reason
        super()._append_result(result)
        self.campaign.record_round(
            self.round_number(result.iteration),
            result,
            self.agent.reads_this_call,
            active_seconds=max(0.0, ended - self.round_starts[-1]),
        )
