# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Bench tool — wall-clock GPU kernel benchmarks with proper synchronization."""

from __future__ import annotations

import asyncio
import os
import re
import sys
from collections.abc import Callable
from typing import Any

from kernel_agents.mcp_server.tools.test import driver_output_tail

# Env-overridable (behaviour-preserving default) — see test.py for the rationale.
_DEFAULT_BENCH_TIMEOUT = int(os.environ.get("FORGE_BENCH_TIMEOUT_SEC", "300"))


def _augment_with_roofline(result: dict, full_output: str) -> None:
    """Fold a MAF-roofline verdict into the bench result when the driver reports the
    kernel's FLOPs + HBM bytes.

    The roofline module (pipeline/roofline.py) has the gfx950 MAF peaks and the
    compute-vs-memory-bound + lever recommendation, but nothing WIRED it into the
    run/loop — so a fellow had to re-derive "compute-bound, raise MFMA utilization"
    from occupancy by hand every time. If the driver prints ``flops:`` and
    ``hbm_bytes:`` (and optionally ``dtype:``), we compute the verdict ONCE here so
    both run-mode (fellow reads mcp__gpu__bench) and loop-mode (runner feeds it to
    the PMC hint) get an explicit, quantified steering directive from the first bench.

    No-op (and never raises) when the markers are absent or the module is missing —
    behaviour-preserving for every existing driver that doesn't emit them.
    """
    median = result.get("median_ms")
    if not median or median <= 0:
        return
    fm = re.search(r"flops:\s*([\d.eE+]+)", full_output)
    bm = re.search(r"hbm_bytes:\s*([\d.eE+]+)", full_output)
    if not (fm and bm):
        return
    try:
        flops = float(fm.group(1))
        hbm_bytes = float(bm.group(1))
        if flops <= 0 or hbm_bytes <= 0:
            return
        dm = re.search(r"\bdtype:\s*([a-zA-Z0-9]+)", full_output)
        dtype = dm.group(1).lower() if dm else "bf16"
        from kernel_agents.pipeline.roofline import (
            analyze_measured,
            arch_for,
            roofline_directive,
        )
        arch = arch_for(os.environ.get("GPU_TARGET", ""))
        analysis = analyze_measured(flops, hbm_bytes, median * 1000.0, dtype=dtype, arch=arch)
        directive = roofline_directive(analysis)
    except (KeyError, ValueError):
        return
    if not directive:
        return
    result["roofline"] = analysis
    result["roofline_directive"] = directive
    result["message"] = f"{result.get('message', '')}\n  [roofline] {directive}"


async def bench_wallclock(
    driver_script: str,
    driver_args: list[str] | None = None,
    warmup_iters: int = 10,
    bench_iters: int = 30,
    timeout_sec: int = _DEFAULT_BENCH_TIMEOUT,
    on_result: Callable[[dict[str, Any]], None] | None = None,
) -> dict:
    """Run a wall-clock benchmark with GPU synchronization.

    The driver script should accept --warmup, --iters, --bench-mode flags
    and print "wall_ms: XX.XX" for each measured iteration or a single
    summary line.

    Alternatively, the driver can print "median_ms: XX.XX" directly.

    ROOFLINE (opt-in): if the driver ALSO prints ``flops: <F>`` and
    ``hbm_bytes: <B>`` (and optionally ``dtype: <bf16|fp8|fp4|...>``) for the
    kernel/shape it timed, the result gains a ``roofline`` analysis + a
    ``roofline_directive`` (e.g. "COMPUTE-BOUND at 2% of the MAF FLOP roofline
    -> raise MFMA utilization"), folded into ``message``. Run-mode fellows see
    it in mcp__gpu__bench; the loop feeds it to the next-iteration hint. Arch
    comes from $GPU_TARGET. Absent the markers this is a no-op.

    Args:
        driver_script: Path to Python benchmark driver.
        driver_args: Additional arguments.
        warmup_iters: Warmup iterations (not timed).
        bench_iters: Timed iterations.
        timeout_sec: Maximum runtime.

    Returns:
        Dict with: median_ms, min_ms, max_ms, all_times, message.
    """
    args = (driver_args or []) + [
        "--warmup", str(warmup_iters),
        "--iters", str(bench_iters),
        "--bench-mode",
    ]
    cmd = [sys.executable, driver_script] + args

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
    except asyncio.TimeoutError:
        proc.kill()
        return {"success": False, "message": f"TIMEOUT after {timeout_sec}s"}

    stdout_text = stdout.decode(errors="replace")
    stderr_text = stderr.decode(errors="replace")
    full_output = stdout_text + "\n" + stderr_text

    if proc.returncode != 0:
        return {
            "success": False,
            "message": f"BENCH CRASHED (exit {proc.returncode})",
            "output": driver_output_tail(stdout_text, stderr_text, 2000),
        }

    # Parse individual wall_ms values
    times = [float(m) for m in re.findall(r"wall_ms:\s*([\d.]+)", full_output)]

    # Or parse a single median_ms
    median_match = re.search(r"median_ms:\s*([\d.]+)", full_output)

    if times:
        times_sorted = sorted(times)
        median = times_sorted[len(times_sorted) // 2]
        result = {
            "success": True,
            "median_ms": median,
            "min_ms": min(times),
            "max_ms": max(times),
            "n_samples": len(times),
            "all_times_ms": times,
            "message": (
                f"BENCH: median={median:.4f} ms "
                f"(min={min(times):.4f}, max={max(times):.4f}, n={len(times)})"
            ),
        }
        _augment_with_roofline(result, full_output)
        if on_result:
            on_result(result)
        return result
    elif median_match:
        median = float(median_match.group(1))
        result = {
            "success": True,
            "median_ms": median,
            "message": f"BENCH: median={median:.4f} ms",
        }
        _augment_with_roofline(result, full_output)
        if on_result:
            on_result(result)
        return result
    else:
        return {
            "success": False,
            "message": "NO TIMING DATA in output. Driver must print 'wall_ms: X.XX' or 'median_ms: X.XX'.",
            "output": driver_output_tail(stdout_text, stderr_text),
        }
