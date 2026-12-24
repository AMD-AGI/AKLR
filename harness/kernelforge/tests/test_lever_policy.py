# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for the plateau → diversify lever policy.

On a plateau the loop must switch to a *different* lever family (basin) rather than tuning
the current one, and treat the AMD microarch knobs as a checklist to try or rule out.
"""

from __future__ import annotations

from kernel_agents.pipeline.lever_policy import (
    LEVER_FAMILIES,
    MICROARCH_LEVERS,
    detect_lever_families,
    detect_microarch_levers,
    diversify_directive,
    next_lever_family,
    pending_microarch_levers,
)


def test_next_family_prefers_untried():
    # split_k already tried -> steer to the first untried family in order.
    fam = next_lever_family("split_k", {"split_k"})
    assert fam in LEVER_FAMILIES and fam != "split_k"
    assert fam == "mfma_small_n"   # first untried in canonical order


def test_next_family_rotates_when_all_tried():
    # everything tried -> rotate to the family after last, never repeat last.
    fam = next_lever_family("split_k", set(LEVER_FAMILIES))
    assert fam != "split_k"
    i = LEVER_FAMILIES.index("split_k")
    assert fam == LEVER_FAMILIES[(i + 1) % len(LEVER_FAMILIES)]


def test_next_family_no_history_returns_first():
    assert next_lever_family(None, set()) == LEVER_FAMILIES[0]


def test_pending_microarch_excludes_attempted():
    pending = pending_microarch_levers({"evict_first", "waves_per_eu"})
    assert "evict_first" not in pending and "waves_per_eu" not in pending
    assert "matrix_instr_nonkdim" in pending
    assert pending == [lev for lev in MICROARCH_LEVERS if lev not in {"evict_first", "waves_per_eu"}]


def test_detect_families_from_source():
    src = "SPLIT_K = 4\nwaves_per_eu=2\ntl.load(p, eviction_policy='evict_first')"
    fams = detect_lever_families(src)
    assert "split_k" in fams and "occupancy" in fams and "cache_eviction" in fams


def test_detect_microarch_levers_from_source():
    src = "matrix_instr_nonkdim=16, num_warps=2  # ENABLE_AMD_BUFFER_LOADS handled by env"
    got = detect_microarch_levers(src)
    assert "matrix_instr_nonkdim" in got and "ENABLE_AMD_BUFFER_LOADS" in got
    assert "evict_first" not in got


def test_diversify_directive_names_new_family_and_pending_levers():
    d = diversify_directive("split_k", {"split_k"}, {"waves_per_eu"})
    assert "mfma_small_n" in d                       # steer to a new basin
    assert "matrix_instr_nonkdim" in d               # an untried microarch lever named
    # the "not yet attempted" checklist must exclude the already-attempted waves_per_eu
    checklist = d.split("not yet attempted: ")[1].split(".")[0]
    assert "waves_per_eu" not in checklist


def test_diversify_directive_when_all_levers_attempted():
    d = diversify_directive("occupancy", set(LEVER_FAMILIES), set(MICROARCH_LEVERS))
    # no pending checklist, but still steers to a rotated family and suggests stacking.
    assert "Switch lever family" in d and "combine levers" in d
