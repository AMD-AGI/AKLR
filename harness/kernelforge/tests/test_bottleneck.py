# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for fine-grained bottleneck attribution + the oracle verdict.

Cases are grounded in real campaign numbers (bf16 flash-attn on gfx950): 244 VGPR
-> 2 waves/SIMD occupancy ceiling; the softmax-oracle 82% -> 86% MFMA-util
upper bound falling short of the 93% a 1500-TFLOP/s target would need.
"""
from kernel_agents.pipeline.bottleneck import (
    Attribution,
    attribute,
    occupancy_headroom_vgpr,
    oracle_decision,
    oracle_verdict,
    waves_per_simd,
)


# --- register-file occupancy model --------------------------------------------
def test_waves_per_simd_gfx950():
    assert waves_per_simd(244, "gfx950") == 2      # 512 // 244
    assert waves_per_simd(120, "gfx950") == 4      # 512 // 120
    assert waves_per_simd(64, "gfx950") == 8
    assert waves_per_simd(0) is None


def test_occupancy_headroom_flags_vgpr_ceiling():
    # 244 VGPR -> 2 waves; +1 wave needs budget 512//3=170 -> shed 74 (>> tight).
    assert occupancy_headroom_vgpr(244, "gfx950") == 74
    # 120 VGPR -> 4 waves; +1 needs 512//5=102 -> shed 18 (cheap headroom).
    assert occupancy_headroom_vgpr(120, "gfx950") == 18


# --- attribution decision tree ------------------------------------------------
def test_at_ceiling_stops():
    a = attribute(wait_mfma_ratio=3.0, roofline_frac=0.93)
    assert a.klass == "AT_CEILING" and a.confidence == "HIGH"


def test_launch_starved_takes_priority():
    a = attribute(wait_mfma_ratio=3.0, workgroups=8, cu_count=256)
    assert a.klass == "LAUNCH_STARVED"
    assert "grid" in a.directive.lower() or "split-k" in a.directive.lower()


def test_memory_latency_vs_lds():
    lds = attribute(wait_mfma_ratio=15.0, wait_lds=140, wait_any=200, workgroups=16384)
    assert lds.klass == "LDS_BOUND"
    hbm = attribute(wait_mfma_ratio=15.0, wait_lds=10, wait_any=200, workgroups=16384)
    assert hbm.klass == "MEMORY_LATENCY"


def test_vgpr_ceilinged_is_the_key_correction():
    # Plenty of workgroups + compute-bound, but 244 VGPR => occupancy is dead.
    a = attribute(wait_mfma_ratio=3.0, workgroups=16384, cu_count=256, vgpr=244)
    assert a.klass == "VGPR_CEILINGED" and a.confidence == "HIGH"
    assert "waves_per_eu" in a.directive  # explicitly warns off the wrong lever


def test_compute_feed_is_honest_and_names_a_probe():
    # low VGPR (not ceilinged), compute-bound, well-fed grid -> ambiguous.
    a = attribute(wait_mfma_ratio=3.0, workgroups=16384, cu_count=256, vgpr=120,
                  valu_count=470, mfma_count=100)
    assert a.klass == "COMPUTE_FEED" and a.confidence == "LOW"
    assert "ORACLE" in a.next_probe          # names the cheapest disambiguating probe
    assert "cut VALU" in a.directive         # warns against the instruction-ratio hunch


def test_non_mfma_kernel_does_not_use_wait_mfma_memory_rule():
    a = attribute(
        wait_mfma_ratio=float("inf"),
        workgroups=384,
        cu_count=256,
        mfma_count=0,
        simd_utilization=0.30,
        l2_hit_rate_pct=73.0,
        vmem_latency_cycles=668.0,
    )
    assert a.klass == "CONTROL_LATENCY"
    assert "non-MFMA" in a.directive
    assert "ATT" in a.next_probe


def test_full_pmc_can_distinguish_runtime_occupancy_lds_and_atomics():
    launch = attribute(
        wait_mfma_ratio=float("inf"),
        workgroups=198,
        cu_count=256,
        mean_occupancy_per_cu=0.16,
        simd_utilization=0.04,
    )
    assert launch.klass == "LAUNCH_STARVED"

    lds = attribute(
        wait_mfma_ratio=30.0,
        workgroups=288,
        cu_count=256,
        mfma_count=24_576,
        lds_bank_conflict_pct=39.9,
    )
    assert lds.klass == "LDS_BOUND"

    atomic = attribute(
        wait_mfma_ratio=float("inf"),
        workgroups=384,
        cu_count=256,
        serialized_atomic_ratio=0.25,
    )
    assert atomic.klass == "ATOMIC_BOUND"


def test_only_ambiguous_class_carries_a_next_probe():
    confident = attribute(wait_mfma_ratio=3.0, workgroups=8, cu_count=256)
    assert confident.next_probe == ""


# --- oracle verdict (the cheap GO/STOP before a rewrite) ----------------------
def test_oracle_stop_when_component_not_the_bubble():
    # softmax-free lifts util 82% -> 83% only: not the bubble.
    v = oracle_verdict(0.82, 0.83, 0.90)
    assert v.go is False and "not" in v.rationale.lower()


def test_oracle_stop_when_ceiling_below_target():
    # the real bf16 case: softmax-free reaches 86%, but 1500 TFLOP/s needs 93%.
    v = oracle_verdict(0.82, 0.86, 0.93)
    assert v.go is False and "unreachable" in v.rationale.lower()


def test_oracle_go_when_on_path_and_ceiling_clears_target():
    v = oracle_verdict(0.55, 0.95, 0.90)
    assert v.go is True


def test_oracle_discounts_a_rewrite_that_lowers_occupancy():
    # component is on the path (0.70 -> 0.90) and target 0.85 < oracle 0.90,
    # but a 4-wave rewrite halves occupancy -> discounted ceiling 0.70+0.7*0.20=0.84 < 0.85.
    keep = oracle_verdict(0.70, 0.90, 0.85, occupancy_preserving=True)
    drop = oracle_verdict(0.70, 0.90, 0.85, occupancy_preserving=False)
    assert keep.go is True and drop.go is False


def test_attribution_is_frozen_dataclass():
    a = attribute(wait_mfma_ratio=3.0, workgroups=8, cu_count=256)
    assert isinstance(a, Attribution)


# --- oracle_decision: wall-clock timings -> the same GO/STOP -------------------
def test_oracle_decision_stop_when_bypass_barely_moves_clock():
    # component off the critical path: removing it changes nothing -> not the bubble.
    d = oracle_decision(100.0, 99.5, stock_frac=0.80, target_frac=0.90)
    assert d["go"] is False and d["speedup"] < 1.01
    assert "not" in d["rationale"].lower()


def test_oracle_decision_matches_the_real_bf16_softmax_case():
    # softmax bypass buys ~5% wall-clock; stock is at 82% of roofline, target 93%.
    # ceiling = 0.82 * (100/95) = 0.863 < 0.93 -> unreachable, exactly the campaign call.
    d = oracle_decision(100.0, 95.0, stock_frac=0.82, target_frac=0.93)
    assert d["go"] is False and "unreachable" in d["rationale"].lower()
    assert 0.86 <= d["ceiling_frac"] <= 0.87


def test_oracle_decision_go_when_ceiling_clears_target():
    # big bypass speedup lifts 0.55 -> min(1, 0.55*1.667)=0.917 > 0.90 -> GO.
    d = oracle_decision(100.0, 60.0, stock_frac=0.55, target_frac=0.90)
    assert d["go"] is True and d["ceiling_frac"] >= 0.90


def test_oracle_decision_ceiling_is_capped_at_one():
    d = oracle_decision(100.0, 40.0, stock_frac=0.80, target_frac=0.95)
    assert d["ceiling_frac"] == 1.0


def test_oracle_decision_speedup_fallback_without_roofline():
    go = oracle_decision(100.0, 50.0, target_speedup=1.5)      # 2.0x >= 1.5x
    assert go["go"] is True and go["ceiling_frac"] is None
    stop = oracle_decision(100.0, 95.0, target_speedup=1.5)    # 1.05x < 1.5x
    assert stop["go"] is False


def test_oracle_decision_guards_bad_timings_and_missing_target():
    bad = oracle_decision(0.0, 10.0, stock_frac=0.8, target_frac=0.9)
    assert bad["go"] is False and "invalid" in bad["rationale"].lower()
    try:
        oracle_decision(100.0, 50.0)  # no target of either kind
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError when no target is supplied")
