# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Roofline-into-bench wiring: bench_wallclock folds a MAF-roofline steering directive
into its result when the driver reports flops + hbm_bytes, and is a no-op otherwise.

This is the P1-8 fix — pipeline/roofline.py had the gfx950 MAF peaks + the compute/
memory-bound lever, but nothing wired it into the run/loop, so a fellow re-derived the
bound from occupancy by hand every iteration."""
from __future__ import annotations

from kernel_agents.mcp_server.tools.bench import _augment_with_roofline
from kernel_agents.pipeline.roofline import GFX942, GFX950, arch_for


def _prefill_output(median_ms: float, S: int = 1024) -> tuple[str, dict]:
    NH, QK, VD = 128, 576, 512
    flops = 0.5 * S * S * NH * (QK + VD) * 2
    hbm = (S * NH * QK + S * QK + S * NH * VD) * 2
    out = f"median_ms: {median_ms}\nflops: {flops:.6e}\nhbm_bytes: {hbm:.6e}\ndtype: bf16\n"
    res = {"success": True, "median_ms": median_ms, "message": f"BENCH: median={median_ms} ms"}
    return out, res


def test_augment_adds_compute_bound_directive():
    out, res = _prefill_output(5.10)
    _augment_with_roofline(res, out)
    assert "roofline" in res and "roofline_directive" in res
    assert res["roofline"]["bound"] == "compute"          # AI ~510 -> compute-bound
    assert 0 < res["roofline"]["roofline_frac"] < 0.1     # ~2.3% of MAF
    assert "COMPUTE-BOUND" in res["roofline_directive"]
    assert res["roofline_directive"] in res["message"]    # folded into the agent-visible message


def test_faster_kernel_reads_higher_roofline_frac():
    slow = {"success": True, "median_ms": 5.10, "message": "m"}
    fast = {"success": True, "median_ms": 0.322, "message": "m"}  # ~the baseline
    _augment_with_roofline(slow, _prefill_output(5.10)[0])
    _augment_with_roofline(fast, _prefill_output(0.322)[0])
    assert fast["roofline"]["roofline_frac"] > slow["roofline"]["roofline_frac"]


def test_noop_without_flops_markers():
    res = {"success": True, "median_ms": 5.10, "message": "BENCH: median=5.10 ms"}
    _augment_with_roofline(res, "median_ms: 5.10\n")     # no flops/hbm_bytes
    assert "roofline" not in res and "roofline_directive" not in res


def test_noop_on_missing_median():
    res = {"success": False, "message": "NO TIMING DATA"}
    _augment_with_roofline(res, "flops: 1e11\nhbm_bytes: 1e8\n")
    assert "roofline" not in res


def test_arch_for_prefix_and_default():
    assert arch_for("gfx950") is GFX950
    assert arch_for("gfx950:sramecc+:xnack-") is GFX950   # variant suffix
    assert arch_for("gfx942") is GFX942
    assert arch_for("") is GFX950                          # default
    assert arch_for("gfx1250") is GFX950                   # unknown -> default


def test_bench_keeps_the_full_precision_of_a_short_kernel(tmp_path):
    """A 2% KEEP decision on a 0.0012 ms kernel needs more than four decimals."""
    import asyncio

    from kernel_agents.mcp_server.tools.bench import bench_wallclock

    driver = tmp_path / "driver.py"
    driver.write_text("print('median_ms: 0.001234567')\n")
    result = asyncio.run(bench_wallclock(str(driver)))
    assert result["median_ms"] == 0.001234567 and "median=0.0012 ms" in result["message"]
    driver.write_text("for t in (0.00121, 0.00123, 0.00125):\n    print(f'wall_ms: {t}')\n")
    result = asyncio.run(bench_wallclock(str(driver)))
    assert result["median_ms"] == 0.00123 and result["min_ms"] == 0.00121 and result["max_ms"] == 0.00125
