# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The engine's ``IterationLoop``, stopped and recorded as forge-loop's campaign is.

Import it only after ``kernelforge.utils.loop`` has set the environment: the engine's bench module reads its timeout when
it is imported.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

from kernel_agents.loop.runner import IterationLoop, IterationResult

from kernelforge.utils.campaign import Campaign
from kernelforge.utils.gpu import STOPPED_WAITING
from kernelforge.utils.tlx_rule import TlxRule

# --early-stop: the campaign ends after this many rounds in a row kept nothing.
EARLY_STOP_ROUNDS = 8


class AklrIterationLoop(IterationLoop):
    """Stops at ``.stop``, the deadline, ``--max-rounds`` or, with ``--early-stop``, a run of rounds that kept
    nothing; numbers rounds across sessions; tells the driver adapter the kernel kept so far; records each round
    and then waits for ``--after-round``."""

    def __init__(self, *args, campaign: Campaign, offset: int, settings, agent, **kwargs):
        super().__init__(*args, **kwargs)
        self.campaign = campaign
        self.offset = offset
        self.settings = settings
        self.agent = agent
        self.deadline = time.time() + settings.max_hours * 3600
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

    def _is_budget_exhausted(self) -> bool:
        rounds = self.campaign.rounds()
        if (self.campaign.workspace / ".stop").exists():
            self.stop_reason = "stopped"
        elif self.settings.max_rounds and len(rounds) >= self.settings.max_rounds:
            self.stop_reason = "max_rounds"
        elif time.time() >= self.deadline:
            self.stop_reason = "budget_exhausted"
        elif (
            self.settings.early_stop
            and len(rounds) >= EARLY_STOP_ROUNDS
            and not any(entry.get("kept") for entry in rounds[-EARLY_STOP_ROUNDS:])
        ):
            self.stop_reason = "plateaued"
        return bool(self.stop_reason)

    def _is_plateaued(self) -> bool:
        return False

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
            return
        super()._append_result(result)
        self.campaign.record_round(self.round_number(result.iteration), result, self.agent.reads_this_call)
        if self.settings.after_round:
            # Every recorded round, an early one the engine goes straight on from too, reaches the command once.
            timeout = self.settings.after_round_timeout_sec
            try:
                outcome = subprocess.run(self.settings.after_round, check=False, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                outcome = f"timed out after {timeout} s"
            except OSError as error:
                outcome = error.strerror
            if outcome:
                print(
                    f"  [after-round] {self.settings.after_round[0]} failed ({outcome}); the campaign goes on"
                )
