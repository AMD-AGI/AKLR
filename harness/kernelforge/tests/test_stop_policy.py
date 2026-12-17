# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for the roofline-aware stop policy.

A plateau is a budget signal, not a quality signal. Stopping is justified when the best
is near its MAF roofline (little headroom) OR the plateau has persisted past a deeper
window; far below the roofline a shallow plateau must NOT stop the search.
"""

from __future__ import annotations

from kernel_agents.pipeline.stop_policy import plateau_reason, should_stop_on_plateau


def test_near_roofline_stops_on_shallow_plateau():
    # 70% of roofline (>= 0.6): a shallow plateau is enough to stop.
    assert should_stop_on_plateau(0.70, plateau_rounds=3, shallow_window=3, deep_window=6)


def test_far_from_roofline_does_not_stop_on_shallow_plateau():
    # 20% of roofline: a shallow plateau must keep going (real headroom remains).
    assert not should_stop_on_plateau(0.20, plateau_rounds=3, shallow_window=3, deep_window=6)


def test_far_from_roofline_stops_after_deep_plateau():
    # Even far below roofline, a deep plateau eventually justifies stopping (don't loop forever).
    assert should_stop_on_plateau(0.20, plateau_rounds=6, shallow_window=3, deep_window=6)
    assert not should_stop_on_plateau(0.20, plateau_rounds=5, shallow_window=3, deep_window=6)


def test_unknown_roofline_uses_shallow_window():
    # No roofline estimate -> preserve the old shallow-plateau behavior.
    assert should_stop_on_plateau(None, plateau_rounds=3, shallow_window=3, deep_window=6)
    assert not should_stop_on_plateau(None, plateau_rounds=2, shallow_window=3, deep_window=6)


def test_exactly_at_roofline_frac_is_near():
    # Boundary: achieved == roofline_frac counts as "near" (not far), so shallow stops.
    assert should_stop_on_plateau(0.60, plateau_rounds=3, shallow_window=3,
                                  deep_window=6, roofline_frac=0.60)


def test_deep_window_never_below_shallow():
    # A misconfigured deep_window < shallow_window still requires at least shallow_window.
    assert should_stop_on_plateau(0.10, plateau_rounds=3, shallow_window=3, deep_window=1)


def test_plateau_reason_mentions_headroom_when_far():
    msg = plateau_reason(0.2, 3)
    assert "headroom" in msg and "%" in msg


def test_plateau_reason_handles_unknown():
    assert "unknown" in plateau_reason(None, 4)
