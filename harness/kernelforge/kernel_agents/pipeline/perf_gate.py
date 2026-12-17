# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Performance gate — stops KernelForge from banking a *correct-but-slower* kernel.

The 5-stage validation pipeline proves a candidate is NUMERICALLY correct. That is
necessary but NOT sufficient: a kernel can pass every SNR gate and still lose e2e.
The DSv4 ``a16w8`` inline-quant experiment is the canonical miss — it validated at
cos=1.0 but ran ~2.5x slower than the tuned incumbent ``a8w8`` GEMM, a +2ms/step
regression, because the microbench only checked *correctness*, never *speed vs the
kernel it replaces*.

This module is a PURE helper (no GPU/LLM) that turns two device-time measurements
(candidate vs incumbent, at the SAME production shape) into a verdict, and encodes
the failure modes that make an isolated win die e2e. Wire it to the bench seam in a
Stage-6 "speed vs incumbent" gate; keep the decision logic here so it is testable.

Rules this enforces:
  1. WRONG METRIC — a win must be measured in TIME vs the incumbent, not just SNR.
  2. UNTUNED BASELINE — compare against the ACTUAL incumbent kernel (hand-tuned
     library/asm), never a naive reference; beating a reference proves nothing.
  3. PROVISIONAL — a microbench win is provisional until an e2e A/B confirms it on
     the critical path (device time overlapped/hidden e2e does not convert).
"""

from __future__ import annotations

from dataclasses import dataclass

# The recurring reasons an isolated microbench win fails to convert e2e. Surface
# this checklist alongside any provisional win so the human/orchestrator checks it
# before banking. Each was observed at least once in the DSv4 campaign.
WRONG_METRIC_MODES: tuple[tuple[str, str], ...] = (
    ("wrong_metric", "Measured correctness/SNR, not TIME vs the incumbent kernel."),
    ("untuned_baseline", "Compared vs a naive reference, not the hand-tuned incumbent (library/asm)."),
    ("overlap", "Saved device time was overlapped (aux stream / cudagraph); no wall gain."),
    ("wrong_shape", "Benched a favorable shape/config the workload never uses."),
    ("serial_competition", "Under FULL cudagraph kernels are serial; a slower one adds to TPOT."),
)


@dataclass(frozen=True)
class SpeedComparison:
    """Verdict of a candidate-vs-incumbent device-time comparison at one shape."""

    candidate_us: float | None
    incumbent_us: float | None
    min_speedup: float
    shape: str = ""

    @property
    def have_both(self) -> bool:
        return self.candidate_us is not None and self.incumbent_us is not None

    @property
    def speedup(self) -> float | None:
        """incumbent / candidate: >1 means the candidate is faster."""
        if not self.have_both or not self.candidate_us:
            return None
        return self.incumbent_us / self.candidate_us

    @property
    def verdict(self) -> str:
        """FASTER | NEUTRAL | SLOWER | NO_INCUMBENT.

        NO_INCUMBENT is a HARD FAIL: without the incumbent's time we cannot know a
        win is real, so we refuse to pass (this is the a16w8 hole).
        """
        if self.incumbent_us is None or self.candidate_us is None:
            return "NO_INCUMBENT"
        s = self.speedup
        if s >= self.min_speedup:
            return "FASTER"
        if s <= 1.0 / self.min_speedup:
            return "SLOWER"
        return "NEUTRAL"

    @property
    def passed(self) -> bool:
        """Only a real speedup passes. NEUTRAL/SLOWER/NO_INCUMBENT all fail the gate."""
        return self.verdict == "FASTER"

    @property
    def details(self) -> str:
        if self.verdict == "NO_INCUMBENT":
            return (
                "NO incumbent measurement — cannot prove a win. Bench the kernel "
                "being REPLACED at the same shape and compare (mode #1/#2)."
            )
        s = self.speedup
        return (
            f"candidate={self.candidate_us:.1f}us incumbent={self.incumbent_us:.1f}us "
            f"speedup={s:.2f}x (need >={self.min_speedup:.2f}x) -> {self.verdict}"
            + (f" @ {self.shape}" if self.shape else "")
        )


def evaluate_speed(
    candidate_us: float | None,
    incumbent_us: float | None,
    *,
    min_speedup: float = 1.05,
    shape: str = "",
) -> SpeedComparison:
    """Compare candidate vs incumbent device time at one production shape.

    Args:
        candidate_us: candidate kernel device time (us/call), REAL production shape.
        incumbent_us: the kernel being REPLACED, benched at the SAME shape. Required
            — pass None only if genuinely unavailable, which yields a HARD FAIL.
        min_speedup: required margin (default 1.05 = 5%) to absorb bench noise and
            avoid banking a wash that then regresses under serial e2e competition.
        shape: human label of the shape, for the report.
    """
    return SpeedComparison(
        candidate_us=candidate_us,
        incumbent_us=incumbent_us,
        min_speedup=min_speedup,
        shape=shape,
    )


def e2e_confirmation_note(comp: SpeedComparison) -> str:
    """The provisional banner: a microbench FASTER is necessary, not sufficient."""
    if not comp.passed:
        return ""
    modes = "\n".join(f"    - {name}: {why}" for name, why in WRONG_METRIC_MODES)
    return (
        "PROVISIONAL WIN — microbench faster, but confirm with a single-server e2e "
        "A/B (TPOT + coherence) before banking. Device-time speedup only converts if "
        "the kernel is serial on the critical path. Check the failure modes:\n" + modes
    )
