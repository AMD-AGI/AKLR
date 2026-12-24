# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for statistical re-verification of the tracked best.

The loop's tracked ``best_wall_ms`` can be a noise-favorable single sample on these
~5-60us kernels. At the end of the loop the best kernel is re-measured and the median is
treated as authoritative; if the re-measure is slower than the tracked best by more than
the noise floor, the tracked best was inflated.
"""

from __future__ import annotations

from kernel_agents.loop.runner import _reconcile_best


def test_within_noise_is_not_inflated():
    # re-verify 0.8% slower than tracked, on a 2% noise floor -> not inflated
    auth, inflated = _reconcile_best(6.00, 6.05, 2.0)
    assert auth == 6.05 and inflated is False   # re-measured median is authoritative


def test_noise_inflated_best_flagged():
    # tracked kept a lucky-low 5.0; re-verify is 6.0 (20% slower) -> inflated
    auth, inflated = _reconcile_best(5.0, 6.0, 2.0)
    assert auth == 6.0 and inflated is True


def test_no_reverify_keeps_tracked():
    assert _reconcile_best(6.0, None, 2.0) == (6.0, False)
    assert _reconcile_best(6.0, 0.0, 2.0) == (6.0, False)     # bad re-verify ignored


def test_first_measurement_no_tracked():
    assert _reconcile_best(None, 6.0, 2.0) == (6.0, False)


def test_faster_reverify_is_authoritative_not_inflated():
    # re-verify faster than tracked -> take it, never "inflated"
    auth, inflated = _reconcile_best(6.0, 5.5, 2.0)
    assert auth == 5.5 and inflated is False
