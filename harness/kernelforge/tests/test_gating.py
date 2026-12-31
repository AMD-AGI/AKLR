# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for the loop gating (Phase 1): grounding gate, PMC-axis, tried-failed log."""
from __future__ import annotations

from pathlib import Path

from kernel_agents.loop.gating import (
    TriedFailedLog,
    change_signature,
    diff_fingerprint,
    grounding_gaps,
    pmc_axis_conflict,
    required_grounding_files,
)


# ─── PMC-axis conflict ───────────────────────────────────────────────────────

def test_axis_conflict_memory_bound_but_compute_edit():
    diff = "-  num_warps = 4\n+  num_warps = 8\n"
    warn = pmc_axis_conflict("MEMORY-BOUND (wait/MFMA > 10)", diff)
    assert warn and "compute-axis" in warn


def test_axis_conflict_compute_bound_but_memory_edit():
    diff = "-  waves_per_eu = 1\n+  waves_per_eu = 2\n"
    warn = pmc_axis_conflict("COMPUTE-BOUND", diff)
    assert warn and "memory-axis" in warn


def test_no_axis_conflict_when_edit_matches_axis():
    diff = "-  waves_per_eu = 1\n+  waves_per_eu = 2\n"   # memory lever
    assert pmc_axis_conflict("MEMORY-BOUND", diff) is None


def test_no_axis_conflict_when_mixed_or_no_directive():
    mixed = "num_warps=8\nwaves_per_eu=2\n"
    assert pmc_axis_conflict("MEMORY-BOUND", mixed) is None  # touches both → not clear-cut
    assert pmc_axis_conflict("", "num_warps=8") is None      # no directive


# ─── tried-and-failed log ────────────────────────────────────────────────────

def test_tried_failed_dedupes_and_renders():
    log = TriedFailedLog()
    log.record(change_signature("raise num_stages to 4"), "no speedup")
    log.record(change_signature("raise num_stages to 4"), "no speedup")  # dup
    log.record(change_signature("switch BLOCK_M to 64"), "validation failed")
    assert len(log) == 2
    block = log.as_prompt_block()
    assert "ALREADY TRIED" in block and "num_stages" in block and "block_m" in block


def test_change_signature_normalizes():
    assert change_signature("  Raise   num_stages  ") == "raise num_stages"
    assert change_signature("") == ""


def test_diff_fingerprint_ignores_metadata_but_keeps_values():
    first = """diff --git a/k.py b/k.py
@@ -1 +1 @@
-BLOCK = 32
+BLOCK = 64
"""
    relocated = """diff --git a/k.py b/k.py
@@ -99 +99 @@
-  BLOCK = 32
+  BLOCK = 64
"""
    other_value = relocated.replace("64", "128")

    assert diff_fingerprint(first) == diff_fingerprint(relocated)
    assert diff_fingerprint(first) != diff_fingerprint(other_value)


def test_tried_failed_exact_diff_replay_gate():
    log = TriedFailedLog()
    fingerprint = diff_fingerprint("-x = 1\n+x = 2\n")
    log.record("change x", "no speedup", fingerprint)

    assert log.repeated_diff_reason(fingerprint) == "no speedup"
    assert log.repeated_diff_reason(diff_fingerprint("-x = 1\n+x = 3\n")) is None


# ─── Phase 2: warm-start golden lookup ───────────────────────────────────────

def test_golden_lookup_exact_match_only():
    from kernel_agents.loop.gating import golden_lookup
    golden = {
        "sla_fwd|flydsl|gfx950|bf16|batch=1|seq=4096": {"config": {"BLOCK_M": 128}, "wall_ms": 8.8},
    }
    shape = {"batch": 1, "seq": 4096}
    hit = golden_lookup(golden, "sla_fwd", "flydsl", shape)
    assert hit and hit["wall_ms"] == 8.8
    # wrong backend / shape / op → no match (never a fuzzy fallback)
    assert golden_lookup(golden, "sla_fwd", "hip", shape) is None
    assert golden_lookup(golden, "sla_fwd", "flydsl", {"batch": 1, "seq": 8192}) is None
    assert golden_lookup(golden, "other", "flydsl", shape) is None
    # empty backend/shape → None
    assert golden_lookup(golden, "sla_fwd", "", shape) is None
    assert golden_lookup(golden, "sla_fwd", "flydsl", {}) is None


# ─── Fix regressions ─────────────────────────────────────────────────────────

def test_grounding_not_spoofed_by_similar_filename(tmp_path):
    """A similarly-named file must NOT satisfy the requirement (fix #1)."""
    from kernel_agents.loop.gating import grounding_gaps
    kb = tmp_path / "kb"
    (kb / "hip").mkdir(parents=True); (kb / "shared").mkdir(parents=True)
    (kb / "hip" / "pitfalls.md").write_text("# p")
    (kb / "shared" / "gpu_arch_gfx950.md").write_text("# a")
    # reading pitfalls_summary.md must NOT count for pitfalls.md
    reads = [str(kb / "hip" / "pitfalls_summary.md"), str(kb / "shared" / "gpu_arch_gfx950.md")]
    gaps = grounding_gaps("hip", reads, kb)
    assert any("pitfalls.md" in g for g in gaps)
    # reading the real files (any location prefix) satisfies
    reads_ok = ["/work/repo/kb/hip/pitfalls.md", "/x/shared/gpu_arch_gfx950.md"]
    assert grounding_gaps("hip", reads_ok, kb) == []
    # a directory grep of the backend dir counts
    assert not any("pitfalls" in g for g in grounding_gaps("hip", [str(kb / "hip")], kb))


def test_required_files_generalize_to_any_arch(tmp_path):
    """required_grounding_files globs gpu_arch_*.md, not just gfx950 (fix #9)."""
    from kernel_agents.loop.gating import required_grounding_files
    kb = tmp_path / "kb"
    (kb / "hip").mkdir(parents=True); (kb / "shared").mkdir(parents=True)
    (kb / "hip" / "pitfalls.md").write_text("# p")
    (kb / "shared" / "gpu_arch_gfx942.md").write_text("# a")  # different arch
    names = {p.name for p in required_grounding_files("hip", kb)}
    assert names == {"pitfalls.md", "gpu_arch_gfx942.md"}
