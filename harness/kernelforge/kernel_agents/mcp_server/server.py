# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""GPU Toolchain MCP Server — assembles all tools into a single MCP server.

This server provides the fundamental build/test/bench/profile tools that
all fellow agents use. It encodes hard-won methodology:

- Build: always clean stale objects, verify .so deployment
- Test: SNR gating with configurable thresholds
- Bench: wall-clock measurement with proper GPU sync (not isolated calls)
- PMC: rocprofv3 counter collection with automated interpretation
- Registers: VGPR/AGPR/spill analysis with occupancy prediction
"""

from __future__ import annotations

import json
import os


def _default_gpu_target() -> str:
    """Default GPU target when a tool call omits gpu_target.

    Read at CALL time (not import time): the orchestrator sets GPU_TARGET
    before dispatching tools, but this module may be imported earlier. Capturing
    the env at import would freeze a stale fallback (gfx942) that can drift from
    Config.from_env(), causing build/registers to compile for a different arch
    than the orchestrator + task YAML + fellow prompts advertise.
    """
    return os.getenv("GPU_TARGET", "gfx942")
from typing import Any

from kernel_agents.mcp_server.tools.bench import bench_wallclock
from kernel_agents.mcp_server.tools.build import generic_build, triton_build
from kernel_agents.mcp_server.tools.oracle import run_oracle
from kernel_agents.mcp_server.tools.pmc import COUNTER_SETS, profile_pmc
from kernel_agents.mcp_server.tools.registers import check_registers
from kernel_agents.mcp_server.tools.test import test_correctness

# Optional hook fired with each bench result dict (has median_ms, success, ...). The run
# orchestrator registers it to keep-best (run mode has no revert) and restore the fastest
# verified kernel on exit. See orchestrator/agent.py and orchestrator/best_tracker.py.
_bench_result_hook = None


def set_bench_result_hook(fn):
    """Register (or clear, with None) a callback fired after every `bench` tool call."""
    global _bench_result_hook
    _bench_result_hook = fn


# Optional injectable per-candidate bencher for the `sweep` tool, so the handler unit-tests
# without a GPU (default None -> the real subprocess bencher).
_sweep_bench_one = None


def set_sweep_bench_one(fn):
    global _sweep_bench_one
    _sweep_bench_one = fn


async def _run_sweep_tool(args: dict) -> dict:
    """Execute the `sweep` tool: generate the joint candidate grid, prune launch-starved
    configs by occupancy, fan the rest out across the GPU pool, return the fastest correct
    config + a ranked table. The GPU pool is KF_SWEEP_GPUS (comma ids) or GPU 0; the loop must
    run with those GPUs visible to actually parallelize."""
    from kernel_agents.mcp_server.tools.sweep import plan_and_run_sweep
    from kernel_agents.pipeline.hardware import resolve_cu_count
    from kernel_agents.pipeline.sweep import SweepSpec

    spec = SweepSpec(axes={k: list(v) for k, v in (args.get("axes") or {}).items()})
    if not spec.generate():
        return {"success": False, "message": "sweep: `axes` produced no candidates."}

    gpus = [int(x) for x in os.getenv("KF_SWEEP_GPUS", "").split(",") if x.strip()] or [0]
    out = await plan_and_run_sweep(
        args["driver_script"], spec, M=args.get("M"), N=args.get("N"),
        cu_count=resolve_cu_count(os.getenv("GPU_TARGET")), gpus=gpus,
        config_env_var=args.get("config_env_var", "KF_CONFIG"),
        driver_args=args.get("driver_args"), min_occ=args.get("min_occ", 0.5),
        _bench_one=_sweep_bench_one,
    )
    best = out["best"]
    ok = sorted((r for r in out["results"] if r.get("wall_ms") and r.get("correct")),
                key=lambda r: r["wall_ms"])
    return {
        "success": best is not None,
        "n_candidates": len(out["candidates"]),
        "n_pruned": len(out["pruned"]),
        "n_benched": len(out["kept"]),
        "gpus": gpus,
        "best_config": best["config"] if best else None,
        "best_ms": best["wall_ms"] if best else None,
        "ranked": [{"ms": r["wall_ms"], "gpu": r["gpu"], "config": r["config"]} for r in ok[:12]],
        "message": (f"Swept {len(out['candidates'])} candidates ({len(out['pruned'])} pruned by "
                    f"occupancy) across {len(gpus)} GPU(s); "
                    + (f"best {best['wall_ms']*1000:.2f} us {best['config']}" if best
                       else "no correct candidate.")),
    }


def _text_result(data: dict) -> dict:
    """Format a tool result as MCP text content."""
    return {"content": [{"type": "text", "text": json.dumps(data, indent=2, default=str)}]}


# ─── Tool schemas ───
# These define the MCP tool interface. The actual implementation delegates
# to the async functions in tools/*.py.

TOOL_DEFINITIONS = [
    {
        "name": "build",
        "description": (
            "Build a GPU kernel. Supports backends: triton (import check), "
            "generic (arbitrary command)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "backend": {
                    "type": "string",
                    "enum": ["triton", "generic"],
                    "description": "Build backend to use.",
                },
                "build_dir": {
                    "type": "string",
                    "description": "Working directory for the build command (generic only).",
                },
                "kernel_path": {
                    "type": "string",
                    "description": "Path to kernel source file (triton only).",
                },
                "command": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Build command (generic only).",
                },
                "gpu_target": {
                    "type": "string",
                    "default": _default_gpu_target(),
                    "description": "GPU target architecture.",
                },
            },
            "required": ["backend"],
        },
    },
    {
        "name": "test",
        "description": (
            "Run kernel correctness test with SNR gating. The driver script must print "
            "'SNR: XX.XX dB' or 'allclose: True/False'. Returns PASS/FAIL verdict. "
            "NEVER proceed to benchmarking if this returns FAIL."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "driver_script": {
                    "type": "string",
                    "description": "Path to Python test driver.",
                },
                "driver_args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Additional args for the driver.",
                },
                "snr_threshold": {
                    "type": "number",
                    "default": 30.0,
                    "description": "Minimum SNR in dB to pass.",
                },
            },
            "required": ["driver_script"],
        },
    },
    {
        "name": "bench",
        "description": (
            "Run wall-clock GPU benchmark. Uses in-context measurement (NOT isolated "
            "kernel calls). Driver must print 'wall_ms: X.XX' per iteration or "
            "'median_ms: X.XX' summary. Returns median/min/max times."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "driver_script": {
                    "type": "string",
                    "description": "Path to Python benchmark driver.",
                },
                "driver_args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Additional args for the driver.",
                },
                "warmup_iters": {
                    "type": "integer",
                    "default": 10,
                    "description": "Number of warmup iterations.",
                },
                "bench_iters": {
                    "type": "integer",
                    "default": 30,
                    "description": "Number of timed iterations.",
                },
            },
            "required": ["driver_script"],
        },
    },
    {
        "name": "oracle",
        "description": (
            "Cheap GO/STOP before an expensive rewrite. Benches the stock kernel AND a "
            "component-BYPASSED variant, then decides whether optimizing that component "
            "can reach your target — self-running the falsification the loop's bottleneck "
            "attribution names when a kernel is compute-bound-but-ambiguous. YOU supply the "
            "bypass (its construction is backend-specific): oracle_args (driver flags that "
            "skip the component, e.g. an env-gated --bypass-softmax) and/or a separate "
            "oracle_driver. The bypassed variant is intentionally wrong, so it is timed "
            "only, never correctness-gated. Give target_frac (achieved MAF-roofline "
            "fraction you're aiming for; needs the driver to print flops:/hbm_bytes:) or "
            "target_speedup (whole-kernel speedup needed). Returns GO/STOP + both timings: "
            "STOP if the bypass barely moves the clock (component isn't the bubble) or its "
            "ceiling still can't clear the target (unreachable via this lever)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "stock_driver": {
                    "type": "string",
                    "description": "Path to the Python bench driver for the stock kernel.",
                },
                "stock_args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Args for the stock driver.",
                },
                "oracle_driver": {
                    "type": "string",
                    "description": "Driver for the bypassed variant (defaults to stock_driver).",
                },
                "oracle_args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Args that make the driver skip the suspected component "
                                   "(the agent-supplied bypass mechanism).",
                },
                "target_frac": {
                    "type": "number",
                    "description": "Achieved fraction of the MAF roofline you're aiming for "
                                   "(0..1). Requires flops:/hbm_bytes: in driver output.",
                },
                "target_speedup": {
                    "type": "number",
                    "description": "Whole-kernel speedup needed (fallback when no roofline).",
                },
                "occupancy_preserving": {
                    "type": "boolean",
                    "default": True,
                    "description": "False if the proposed rewrite would lower occupancy, "
                                   "which discounts the reachable ceiling.",
                },
            },
            "required": ["stock_driver"],
        },
    },
    {
        "name": "sweep",
        "description": (
            "Joint config sweep, fanned out across GPUs. Evaluate a Cartesian PRODUCT of "
            "COUPLED config axes (e.g. SPLIT_K x REDUCE_BLOCK x BLOCK_N) in ONE parallel batch "
            "instead of one edit per iteration — a one-variable-at-a-time search MISSES the "
            "joint optimum (the split-K optimum moves with reduce-grid width). Launch-starved "
            "configs are pruned via the occupancy model with NO bench. Returns the fastest "
            "correct config + a ranked table. The driver must read the candidate config from "
            "`config_env_var` (JSON). Use this to tune coupled knobs jointly, then bake the "
            "winning config into the kernel as a single edit."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "axes": {
                    "type": "object",
                    "description": "Map of config key -> list of values to sweep, e.g. "
                                   "{\"SPLIT_K\": [2,3,4,5], \"REDUCE_BLOCK\": [32,64], \"BLOCK_N\": [16,32]}.",
                },
                "driver_script": {"type": "string", "description": "Bench driver reading config_env_var."},
                "config_env_var": {"type": "string", "default": "KF_CONFIG",
                                   "description": "Env var the driver reads for the candidate config."},
                "M": {"type": "integer", "description": "Shape M (for occupancy prune)."},
                "N": {"type": "integer", "description": "Shape N (for occupancy prune)."},
                "K": {"type": "integer", "description": "Shape K."},
                "driver_args": {"type": "array", "items": {"type": "string"},
                                "description": "Extra driver args (e.g. --shape ...)."},
                "min_occ": {"type": "number", "default": 0.5,
                            "description": "Prune configs below this fraction of CU occupancy."},
            },
            "required": ["axes", "driver_script"],
        },
    },
    {
        "name": "pmc",
        "description": (
            "Collect hardware performance counters via rocprofv3. Returns per-kernel "
            "counter values with automated diagnosis (compute-bound/balanced/memory-bound "
            "via wait/MFMA ratio). Available counter sets: "
            + ", ".join(COUNTER_SETS.keys())
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "driver_script": {
                    "type": "string",
                    "description": "Path to Python driver that invokes the kernel.",
                },
                "driver_args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Additional args for the driver.",
                },
                "counters": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Explicit counter list (overrides counter_set).",
                },
                "counter_set": {
                    "type": "string",
                    "enum": list(COUNTER_SETS.keys()),
                    "default": "standard",
                    "description": "Named counter set to use.",
                },
                "execution_mode": {
                    "type": "string",
                    "enum": ["host", "harness"],
                    "default": "host",
                    "description": (
                        "Run rocprofv3 on this host, or delegate profiler "
                        "execution to the workload harness."
                    ),
                },
                "kernel_filter": {
                    "type": "string",
                    "description": "Only return data for kernels matching this substring.",
                },
            },
            "required": ["driver_script"],
        },
    },
    {
        "name": "registers",
        "description": (
            "Analyze register usage (VGPR/AGPR/SGPR/LDS/spill) from a compiled kernel "
            "binary. Reports occupancy prediction for gfx950: ≤256 VGPR = occupancy≥2, "
            ">256 = occupancy=1 only. Spills are flagged as warnings."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "binary_path": {
                    "type": "string",
                    "description": "Path to .so or .hsaco file.",
                },
                "build_dir": {
                    "type": "string",
                    "description": "Directory to search for .so (if binary_path not given).",
                },
                "kernel_name": {
                    "type": "string",
                    "description": "Filter to a specific kernel name.",
                },
                "gpu_target": {
                    "type": "string",
                    "default": _default_gpu_target(),
                    "description": "GPU target for disassembly.",
                },
            },
        },
    },
]


async def handle_tool_call(name: str, arguments: dict[str, Any]) -> dict:
    """Dispatch an MCP tool call to the appropriate handler."""
    if name == "build":
        backend = arguments["backend"]
        if backend == "triton":
            result = await triton_build(
                kernel_path=arguments["kernel_path"],
                gpu_target=arguments.get("gpu_target", _default_gpu_target()),
            )
        elif backend == "generic":
            result = await generic_build(
                command=arguments["command"],
                cwd=arguments.get("build_dir", "."),
            )
        else:
            result = {"success": False, "message": f"Unknown backend: {backend}"}
        return _text_result(result)

    elif name == "test":
        result = await test_correctness(
            driver_script=arguments["driver_script"],
            driver_args=arguments.get("driver_args"),
            snr_threshold=arguments.get("snr_threshold", 30.0),
        )
        return _text_result(result)

    elif name == "bench":
        result = await bench_wallclock(
            driver_script=arguments["driver_script"],
            driver_args=arguments.get("driver_args"),
            warmup_iters=arguments.get("warmup_iters", 10),
            bench_iters=arguments.get("bench_iters", 30),
            on_result=_bench_result_hook,
        )
        return _text_result(result)

    elif name == "oracle":
        result = await run_oracle(
            stock_driver=arguments["stock_driver"],
            stock_args=arguments.get("stock_args"),
            oracle_driver=arguments.get("oracle_driver"),
            oracle_args=arguments.get("oracle_args"),
            target_frac=arguments.get("target_frac"),
            target_speedup=arguments.get("target_speedup"),
            occupancy_preserving=arguments.get("occupancy_preserving", True),
        )
        return _text_result(result)

    elif name == "sweep":
        result = await _run_sweep_tool(arguments)
        return _text_result(result)

    elif name == "pmc":
        result = await profile_pmc(
            driver_script=arguments["driver_script"],
            driver_args=arguments.get("driver_args"),
            counters=arguments.get("counters"),
            counter_set=arguments.get("counter_set", "standard"),
            kernel_filter=arguments.get("kernel_filter"),
            execution_mode=arguments.get("execution_mode", "host"),
        )
        return _text_result(result)

    elif name == "registers":
        result = await check_registers(
            binary_path=arguments.get("binary_path"),
            build_dir=arguments.get("build_dir"),
            kernel_name=arguments.get("kernel_name"),
            gpu_target=arguments.get("gpu_target", _default_gpu_target()),
        )
        return _text_result(result)

    else:
        return _text_result({"success": False, "message": f"Unknown tool: {name}"})


def get_tool_definitions() -> list[dict]:
    """Return MCP tool definitions for registration."""
    return TOOL_DEFINITIONS
