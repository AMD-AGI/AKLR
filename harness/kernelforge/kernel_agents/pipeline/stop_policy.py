# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Roofline-aware stop policy.

A plateau is a *budget* signal, not a *quality* signal: the loop/orchestrator can settle
into a weak local optimum and declare "done" while still far below its own MAF roofline.
This module makes the stop decision pure and testable:

    - Near the roofline (achieved >= ROOFLINE_FRAC * MAF): a *shallow* plateau is enough
      to stop — there's little headroom left, don't burn budget.
    - Far from the roofline: demand a *deeper* plateau before stopping, so the agent keeps
      proposing across a deceptive plateau (the best kernels required crossing one).
    - Roofline unknown (achieved_frac is None): fall back to the shallow window (old behavior).

Kept dependency-free (no roofline import) so callers pass in the already-computed achieved
fraction; see pipeline/roofline.analyze_gemm(...)["frac"].
"""

from __future__ import annotations

from kernel_agents.pipeline.roofline import ROOFLINE_FRAC


def should_stop_on_plateau(
    achieved_frac: float | None,
    plateau_rounds: int,
    *,
    shallow_window: int = 3,
    deep_window: int = 6,
    roofline_frac: float = ROOFLINE_FRAC,
) -> bool:
    """Decide whether a plateau justifies stopping.

    Args:
        achieved_frac: best kernel's achieved throughput as a fraction of its MAF roofline
            (0..1+), or None when no roofline estimate is available.
        plateau_rounds: consecutive iterations without a meaningful improvement.
        shallow_window: plateau length that justifies stopping when near the roofline.
        deep_window: (>= shallow_window) plateau length required to stop when far below it.
        roofline_frac: "near enough" threshold on achieved_frac (default ROOFLINE_FRAC=0.6).

    Returns True iff the loop should stop now.
    """
    window = shallow_window
    if achieved_frac is not None and achieved_frac < roofline_frac:
        window = max(shallow_window, deep_window)
    return plateau_rounds >= window


def plateau_reason(achieved_frac: float | None, plateau_rounds: int,
                   *, roofline_frac: float = ROOFLINE_FRAC) -> str:
    """Human-readable one-liner for logs explaining the plateau verdict."""
    if achieved_frac is None:
        return f"plateau x{plateau_rounds} (roofline unknown)"
    pct = achieved_frac * 100.0
    if achieved_frac < roofline_frac:
        return (f"plateau x{plateau_rounds} but only {pct:.0f}% of roofline "
                f"(<{roofline_frac*100:.0f}%) — real headroom remains")
    return f"plateau x{plateau_rounds} at {pct:.0f}% of roofline — near ceiling"
