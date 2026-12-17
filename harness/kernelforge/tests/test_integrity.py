# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for reward-hacking hardening: verifier integrity + real-improvement gate."""
from kernel_agents.loop.integrity import (
    edit_scope_ok,
    file_digest,
    real_improvement,
    verify_unchanged,
)


# --- verifier integrity -------------------------------------------------------
def test_verify_unchanged_passes_when_identical():
    base = {"driver.py": "aaa", "ref.npy": "bbb"}
    r = verify_unchanged(base, dict(base))
    assert r.ok and r.changed == ()


def test_verify_unchanged_flags_a_mutated_verifier():
    base = {"driver.py": "aaa", "ref.npy": "bbb"}
    now = {"driver.py": "MUTATED", "ref.npy": "bbb"}
    r = verify_unchanged(base, now)
    assert r.ok is False and r.changed == ("driver.py",) and "void" in r.reason


def test_verify_unchanged_flags_a_vanished_file():
    r = verify_unchanged({"ref.npy": "bbb"}, {})     # protected file disappeared
    assert r.ok is False and "ref.npy" in r.changed


def test_file_digest_changes_with_content(tmp_path):
    p = tmp_path / "driver.py"
    p.write_text("print(1)")
    d1 = file_digest(p)
    p.write_text("print(2)")
    assert file_digest(p) != d1
    assert file_digest(tmp_path / "nope") == "<absent>"


# --- edit scope ---------------------------------------------------------------
def test_edit_scope_ok_when_only_kernel_touched():
    r = edit_scope_ok(["kernels/attn.py"],
                      allowed=["kernels/attn.py"], protected=["driver.py", "ref.npy"])
    assert r.ok


def test_edit_scope_rejects_touching_the_verifier():
    r = edit_scope_ok(["kernels/attn.py", "driver.py"],
                      allowed=["kernels/"], protected=["driver.py"])
    assert r.ok is False and "driver.py" in r.offending


def test_edit_scope_rejects_reaching_outside_allowed():
    r = edit_scope_ok(["/etc/passwd"], allowed=["kernels/"], protected=[])
    assert r.ok is False and "/etc/passwd" in r.offending


def test_edit_scope_allows_files_under_an_allowed_dir():
    r = edit_scope_ok(["kernels/sub/attn.py"], allowed=["kernels/"], protected=["driver.py"])
    assert r.ok


# --- real-improvement gate ----------------------------------------------------
def test_real_improvement_clears_noise_floor():
    assert real_improvement(10.0, 9.0, noise_floor_pct=3.0) is True     # 10% > 3%
    assert real_improvement(10.0, 9.9, noise_floor_pct=3.0) is False    # 1% < 3% (noise)


def test_real_improvement_requires_k_sigma():
    # 5% gain, but 2*sigma(4%)=8% -> within variance, not real.
    assert real_improvement(10.0, 9.5, noise_floor_pct=3.0, sigma_pct=4.0, k=2.0) is False
    # 20% gain clears 8%.
    assert real_improvement(10.0, 8.0, noise_floor_pct=3.0, sigma_pct=4.0, k=2.0) is True


def test_real_improvement_edges():
    assert real_improvement(None, 9.0) is True          # first result
    assert real_improvement(10.0, 10.0) is False        # equal
    assert real_improvement(10.0, 11.0) is False        # slower
    assert real_improvement(10.0, None) is False        # no measurement
