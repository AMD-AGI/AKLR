# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Best-verified-kernel tracker for run (orchestrator) mode.

Run mode edits the kernel file in place with NO revert, so the file on disk when the
orchestrator stops can be SLOWER than the best it measured (the agent may wander into a
regression, or be killed mid-edit). This tracker keeps the fastest *verified* kernel seen
during a run so the orchestrator can restore it on exit — the way loop mode already
keeps-best via git.

Pure and dependency-free so it can be unit-tested without a GPU or LLM. Wire it in
``orchestrator/agent.py``: call ``record(...)`` after every verified bench, and on exit
(success / plateau / turn-limit / crash) call ``restore_to(path)``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class BestKernelTracker:
    """Tracks the fastest correct kernel by measured wall_ms.

    If ``snapshot_path`` is set, every new best is *also* written there immediately, so the
    best survives a hard kill / hang that never reaches the orchestrator's clean-exit
    ``restore_to`` (e.g. a SIGKILL while a fellow's background bash wait is hung bypasses
    exit handlers). Recover it afterwards with ``recover(...)``.
    """

    _best_ms: float | None = None
    _best_src: str | None = None
    _n_recorded: int = 0
    snapshot_path: str | None = None

    def record(self, kernel_src: str, wall_ms: float | None, *, correct: bool = True) -> bool:
        """Offer a (kernel source text, measured wall_ms) sample. Returns True iff it
        became the new best. Incorrect or non-positive/None timings are ignored so a
        broken or unbenchable candidate can never overwrite a good best."""
        self._n_recorded += 1
        if not correct or wall_ms is None or wall_ms <= 0:
            return False
        if self._best_ms is None or wall_ms < self._best_ms:
            self._best_ms = float(wall_ms)
            self._best_src = kernel_src
            self._persist_snapshot()
            return True
        return False

    def _persist_snapshot(self) -> None:
        """Atomically write the current best to the sidecar (best-effort; never raises)."""
        if not self.snapshot_path or self._best_src is None:
            return
        try:
            tmp = f"{self.snapshot_path}.tmp"
            with open(tmp, "w") as f:
                f.write(self._best_src)
            os.replace(tmp, self.snapshot_path)   # atomic on POSIX
        except OSError:
            pass   # a failed snapshot must not crash the run; in-memory best still restores

    @property
    def best_ms(self) -> float | None:
        return self._best_ms

    @property
    def best_src(self) -> str | None:
        return self._best_src

    @property
    def has_best(self) -> bool:
        return self._best_src is not None

    def restore_to(self, path) -> bool:
        """Write the best-seen kernel back to ``path``. Returns True iff a best existed and
        was written (i.e. the on-disk kernel now == the fastest verified one). No-op if
        nothing was ever recorded (leave the file untouched)."""
        if not self.has_best:
            return False
        with open(path, "w") as f:
            f.write(self._best_src)
        return True

    @staticmethod
    def recover(snapshot_path, kernel_path) -> bool:
        """Post-mortem recovery for a hard-killed run: if a non-empty best snapshot exists,
        copy it onto ``kernel_path``. Returns True iff a snapshot was restored. Safe to call
        on a clean run (no snapshot ⇒ no-op)."""
        try:
            with open(snapshot_path) as f:
                src = f.read()
        except OSError:
            return False
        if not src.strip():
            return False
        with open(kernel_path, "w") as f:
            f.write(src)
        return True
