# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The oracle tool: a cheap GO/STOP falsification before an expensive rewrite.

The tuning loop's fine-grained attribution (``pipeline/bottleneck.py``) flags a
COMPUTE_FEED kernel as *ambiguous* and names the ORACLE as the cheapest next
probe: bypass the component you suspect is the bubble (softmax, a transpose, a
memory stage), re-measure, and see whether the clock actually moves. This tool
runs that probe end-to-end so the fellow *self-falsifies* instead of guessing —
it benches the stock kernel, benches the bypassed variant, and turns the pair
into a GO/STOP via :func:`oracle_decision`.

Honesty about the seam: constructing the bypass is backend-specific (an env flag
the kernel honours, a driver arg, or a separate driver), so the *agent* supplies
it via ``oracle_args``/``oracle_driver``. What this tool automates is the part
that's tedious and easy to get wrong: measuring both variants under identical
timing and applying the correct Amdahl-on-the-roofline math. The bypassed variant
is intentionally wrong (a component is missing), so it is timed only — never
correctness-gated.
"""

from __future__ import annotations

from typing import Any

from kernel_agents.mcp_server.tools.bench import bench_wallclock
from kernel_agents.pipeline.bottleneck import oracle_decision


def _frac_of(bench_result: dict[str, Any]) -> float | None:
    """Achieved fraction of the MAF roofline from a bench result, or None.

    ``bench_wallclock`` folds this in (as ``result["roofline"]["roofline_frac"]``)
    only when the driver prints ``flops:`` and ``hbm_bytes:``. Absent that, the
    caller falls back to the ``target_speedup`` framing.
    """
    roof = bench_result.get("roofline")
    if isinstance(roof, dict):
        frac = roof.get("roofline_frac")
        if isinstance(frac, (int, float)):
            return float(frac)
    return None


async def run_oracle(
    stock_driver: str,
    stock_args: list[str] | None = None,
    oracle_driver: str | None = None,
    oracle_args: list[str] | None = None,
    target_frac: float | None = None,
    target_speedup: float | None = None,
    occupancy_preserving: bool = True,
    warmup_iters: int = 10,
    bench_iters: int = 30,
) -> dict:
    """Bench stock + a component-bypassed variant, then decide GO/STOP on the component.

    The bypass MUST be supplied by the caller, as at least one of:
      - ``oracle_args``: driver args that make ``stock_driver`` skip the component
        (e.g. an env-gated ``--bypass-softmax``), or
      - ``oracle_driver``: a separate driver that runs the bypassed kernel.
    Give a ``target_frac`` (achieved fraction of the MAF roofline you're aiming for)
    when the driver reports FLOPs/bytes; otherwise give a ``target_speedup`` (the
    whole-kernel speedup you need). Returns the decision plus both timings so the
    fellow sees the evidence, not just the verdict.
    """
    if oracle_driver is None and oracle_args is None:
        return {
            "success": False,
            "message": (
                "oracle needs a bypass variant: pass oracle_args (driver flags that skip "
                "the component) and/or oracle_driver. Constructing the bypass is backend-"
                "specific, so the agent supplies it; this tool measures both and decides."
            ),
        }
    if target_frac is None and target_speedup is None:
        return {
            "success": False,
            "message": (
                "oracle needs a target: target_frac (achieved roofline fraction you're "
                "aiming for) if the driver reports flops:/hbm_bytes:, else target_speedup."
            ),
        }

    stock = await bench_wallclock(
        driver_script=stock_driver,
        driver_args=stock_args,
        warmup_iters=warmup_iters,
        bench_iters=bench_iters,
    )
    if not stock.get("success"):
        return {"success": False, "message": f"stock bench failed: {stock.get('message')}",
                "stock": stock}

    # The bypassed variant is intentionally wrong (a component is missing): time only,
    # never correctness-gate. Reuse the stock driver unless a separate one is given.
    oracle = await bench_wallclock(
        driver_script=oracle_driver or stock_driver,
        driver_args=oracle_args if oracle_args is not None else stock_args,
        warmup_iters=warmup_iters,
        bench_iters=bench_iters,
    )
    if not oracle.get("success"):
        return {"success": False, "message": f"oracle (bypass) bench failed: {oracle.get('message')}",
                "oracle": oracle}

    stock_ms = stock["median_ms"]
    oracle_ms = oracle["median_ms"]
    stock_frac = _frac_of(stock) if target_frac is not None else None

    if target_frac is not None and stock_frac is None:
        return {
            "success": False,
            "message": (
                "target_frac was given but the stock driver reported no flops:/hbm_bytes:, "
                "so the achieved roofline fraction is unknown. Emit those markers, or use "
                "target_speedup instead."
            ),
            "stock_ms": stock_ms,
            "oracle_ms": oracle_ms,
        }

    decision = oracle_decision(
        stock_ms,
        oracle_ms,
        stock_frac=stock_frac,
        target_frac=target_frac,
        target_speedup=target_speedup,
        occupancy_preserving=occupancy_preserving,
    )

    verdict = "GO" if decision["go"] else "STOP"
    return {
        "success": True,
        "go": decision["go"],
        "stock_ms": round(stock_ms, 4),
        "oracle_ms": round(oracle_ms, 4),
        "speedup": decision["speedup"],
        "time_share": decision["time_share"],
        "stock_frac": round(stock_frac, 4) if stock_frac is not None else None,
        "ceiling_frac": decision["ceiling_frac"],
        "message": (
            f"ORACLE {verdict}: stock={stock_ms:.4f} ms, bypass={oracle_ms:.4f} ms "
            f"({decision['speedup']}x). {decision['rationale']}"
        ),
    }
