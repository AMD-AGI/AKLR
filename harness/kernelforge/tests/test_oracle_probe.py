# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for the loop-native oracle-probe policy.

The GO/STOP cases are grounded in the real bf16 softmax numbers (stock 82% of
roofline, a softmax bypass reaching an 86% ceiling below the 93% target -> STOP).
"""
from kernel_agents.loop.oracle_probe import (
    PROBEABLE_KLASS,
    ProbeOutcome,
    interpret_probe,
    probe_directive,
    should_probe,
)


# --- trigger policy -----------------------------------------------------------
def test_probe_fires_only_on_ambiguity_with_oracle_on():
    assert should_probe(klass=PROBEABLE_KLASS, use_oracle=True, already_probed=False)


def test_probe_suppressed_when_oracle_off_or_confident_or_repeated():
    assert not should_probe(klass=PROBEABLE_KLASS, use_oracle=False, already_probed=False)
    assert not should_probe(klass="VGPR_CEILINGED", use_oracle=True, already_probed=False)
    assert not should_probe(klass=PROBEABLE_KLASS, use_oracle=True, already_probed=True)
    assert not should_probe(klass=PROBEABLE_KLASS, use_oracle=True, already_probed=False,
                            have_baseline=False)


# --- the bypass directive -----------------------------------------------------
def test_probe_directive_bypasses_and_promises_revert():
    d = probe_directive("softmax")
    assert "BYPASS" in d and "softmax" in d and "REVERT" in d.upper()
    assert "do not optimize" in d.lower()


# --- GO/STOP interpretation ---------------------------------------------------
def test_interpret_go_when_component_is_the_bottleneck():
    # big bypass speedup, on-path, clears target -> GO.
    o = interpret_probe(stock_ms=100.0, bypass_ms=60.0, component="softmax",
                        stock_frac=0.55, target_frac=0.90)
    assert o.go is True and "GO" in o.steer and "optimize it for real" in o.steer.lower()


def test_interpret_stop_when_bypass_barely_helps():
    o = interpret_probe(stock_ms=100.0, bypass_ms=99.0, component="softmax",
                        stock_frac=0.82, target_frac=0.90)
    assert o.go is False and "STOP" in o.steer and "cannot pay" in o.steer.lower()


def test_interpret_stop_on_the_real_bf16_softmax_case():
    # softmax bypass reaches an 86% ceiling < the 93% target -> unreachable -> STOP.
    o = interpret_probe(stock_ms=100.0, bypass_ms=95.0, component="softmax",
                        stock_frac=0.82, target_frac=0.93)
    assert o.go is False and "unreachable" in o.rationale.lower()


def test_interpret_supports_speedup_fallback():
    o = interpret_probe(stock_ms=100.0, bypass_ms=50.0, target_speedup=1.5)
    assert o.go is True and isinstance(o, ProbeOutcome)
