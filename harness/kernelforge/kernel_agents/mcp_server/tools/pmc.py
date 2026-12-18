# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""PMC tool — hardware performance counter collection via rocprofv3."""

from __future__ import annotations

import asyncio
import glob
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time

from kernel_agents.mcp_server.parsers.rocprofv3 import KernelPMC, parse_rocprofv3_csv
from kernel_agents.pipeline.hardware import DEFAULT_CU_COUNT

# gfx950 groups validated with rocprofv3-avail pmc-check from ROCm 7.2.3.
# Different hardware blocks must be collected in independent passes.
FULL_COUNTER_PASSES = {
    "compute_issue": [
        "SQ_INSTS_VALU",
        "SQ_INSTS_VALU_MFMA_BF16",
        "SQ_INSTS_VALU_MFMA_F8",
        "SQ_INSTS_VALU_MFMA_MOPS_F8",
        "SQ_VALU_MFMA_BUSY_CYCLES",
        "SQ_WAIT_INST_ANY",
        "SQ_BUSY_CU_CYCLES",
        "GRBM_GUI_ACTIVE",
    ],
    "vmem_issue": [
        "SQ_INSTS_VMEM",
        "SQ_INSTS_VMEM_RD",
        "SQ_INSTS_VMEM_WR",
        "SQ_INST_CYCLES_VMEM_RD",
        "SQ_INST_CYCLES_VMEM_WR",
    ],
    "lds_sync": [
        "SQ_INSTS_LDS",
        "SQ_INSTS_LDS_LOAD",
        "SQ_INSTS_LDS_STORE",
        "SQ_LDS_BANK_CONFLICT",
        "SQ_LDS_IDX_ACTIVE",
        "SQ_WAIT_INST_LDS",
        "SQ_LDS_DATA_FIFO_FULL",
        "SQ_LDS_CMD_FIFO_FULL",
    ],
    "wave_occupancy": [
        "SQ_WAVES",
        "SQ_LEVEL_WAVES",
        "SQ_WAVE_CYCLES",
        "SPI_RA_VGPR_SIMD_FULL_CSN",
        "SPI_RA_LDS_CU_FULL_CSN",
        "SPI_RA_WAVE_SIMD_FULL_CSN",
        "SPI_RA_WVLIM_STALL_CSN",
    ],
    "tcc_cache": [
        "TCC_HIT_sum",
        "TCC_MISS_sum",
        "TCC_READ_sum",
        "TCC_WRITE_sum",
    ],
    "tcc_dram": [
        "TCC_EA0_RDREQ_DRAM_sum",
        "TCC_EA0_WRREQ_DRAM_sum",
        "TCC_EA0_RDREQ_DRAM_CREDIT_STALL_sum",
        "TCC_EA0_WRREQ_DRAM_CREDIT_STALL_sum",
    ],
    # FETCH_SIZE and WRITE_SIZE expand to incompatible TCC selector sets on
    # gfx950 and therefore require independent replay passes.
    "hbm_read": ["FETCH_SIZE"],
    "hbm_write": ["WRITE_SIZE"],
    # Only request names exported by current rocprofiler-sdk. Older profiler
    # releases exposed SIMD_UTILIZATION, while SerializedAtomicRatio was never
    # a collectable SDK counter.
    "runtime": ["MeanOccupancyPerCU", "VmemLatency"],
    "atomic": ["TD_ATOMIC_WAVEFRONT_sum"],
}

# Standard counter sets for common analysis patterns.
COUNTER_SETS = {
    "standard": [
        "SQ_INSTS_VALU_MFMA_BF16",
        "SQ_INSTS_VALU_MFMA_F8",
        "SQ_INSTS_VMEM",
        "SQ_WAIT_INST_LDS",
        "SQ_WAIT_INST_ANY",
        # These two fit the same gfx950 pass and prevent high-conflict LDS
        # kernels from collapsing into the generic memory-latency bucket.
        "SQ_LDS_BANK_CONFLICT",
        "SQ_LDS_IDX_ACTIVE",
    ],
    "full": list(
        dict.fromkeys(
            counter
            for pass_counters in FULL_COUNTER_PASSES.values()
            for counter in pass_counters
        )
    ),
    "memory": list(FULL_COUNTER_PASSES["vmem_issue"]),
    "compute": list(FULL_COUNTER_PASSES["compute_issue"]),
    "lds": list(FULL_COUNTER_PASSES["lds_sync"]),
    "waves": list(FULL_COUNTER_PASSES["wave_occupancy"]),
    "tcc_cache": list(FULL_COUNTER_PASSES["tcc_cache"]),
    "tcc_dram": list(FULL_COUNTER_PASSES["tcc_dram"]),
    "hbm_read": list(FULL_COUNTER_PASSES["hbm_read"]),
    "hbm_write": list(FULL_COUNTER_PASSES["hbm_write"]),
    "runtime": list(FULL_COUNTER_PASSES["runtime"]),
    "atomic": list(FULL_COUNTER_PASSES["atomic"]),
}

_PROFILE_EXECUTION_MODES = {"host", "harness"}
PMC_HARNESS_ENV = "KERNEL_FORGE_PMC"
PMC_HARNESS_OUTPUT_DIR_ENV = "KERNEL_FORGE_PMC_OUTPUT_DIR"
PMC_HARNESS_COUNTERS_ENV = "KERNEL_FORGE_PMC_COUNTERS"
PMC_HARNESS_OUTPUT_FORMAT_ENV = "KERNEL_FORGE_PMC_OUTPUT_FORMAT"
DEFAULT_MAX_SUMMARY_KERNELS = 12
_NON_ADDITIVE_COUNTERS = frozenset(
    {"MeanOccupancyPerCU", "SIMD_UTILIZATION", "VmemLatency", "SerializedAtomicRatio"}
)


def _max_summary_kernels() -> int:
    try:
        return max(1, int(os.environ.get("KERNEL_FORGE_PMC_MAX_KERNELS", "")))
    except ValueError:
        return DEFAULT_MAX_SUMMARY_KERNELS


def _framework_rocm_bin() -> str | None:
    """Return the bin dir of the pip ROCm SDK copy if it has a rocprofv3.

    torch built against the pip ROCm SDK loads the ``_rocm_sdk_core`` libraries
    by full path. A rocprofv3 from another ROCm copy (for example /opt/rocm)
    loads a second LLVM into the profiled process, which aborts and then
    hangs. rocprofv3 takes its ROCm root from its own location, so a rocprofv3
    from ``_rocm_sdk_core/bin`` loads the same libraries as torch.
    find_spec locates the package without an import of it or of torch.
    """
    spec = importlib.util.find_spec("_rocm_sdk_core")
    for location in (spec.submodule_search_locations or []) if spec else []:
        bin_dir = os.path.join(location, "bin")
        if os.access(os.path.join(bin_dir, "rocprofv3"), os.X_OK):
            return bin_dir
    return None


def _short_name(name: str, limit: int = 240) -> str:
    if len(name) <= limit:
        return name
    digest = hashlib.sha1(name.encode("utf-8", errors="replace")).hexdigest()[:10]
    return f"{name[:limit - 18]}…#{digest}"


def _short_diagnosis(text: str) -> str:
    return text.split(" — ", 1)[0]


def _kernel_summary_record(kernel: KernelPMC, cu_count: int) -> dict:
    record = {
        "name": _short_name(kernel.kernel_name),
        "name_hash": hashlib.sha1(
            kernel.kernel_name.encode("utf-8", errors="replace")
        ).hexdigest()[:12],
        "counters": kernel.counters,
        "wait_mfma_ratio": round(kernel.wait_mfma_ratio, 2),
        "mfma_busy_pct": (
            round(kernel.mfma_busy_pct, 2)
            if kernel.mfma_busy_pct is not None else None
        ),
        "lds_bank_conflict_pct": (
            round(kernel.lds_bank_conflict_pct, 2)
            if kernel.lds_bank_conflict_pct is not None else None
        ),
        "workgroups": kernel.workgroups,
        "grid_size": kernel.grid_size,
        "workgroup_size": kernel.workgroup_size,
        "dispatch_id": kernel.dispatch_id,
        "duration_ns": kernel.duration_ns,
        "lds_block_size": kernel.lds_block_size,
        "scratch_size": kernel.scratch_size,
        "vgpr_count": kernel.vgpr_count,
        "accum_vgpr_count": kernel.accum_vgpr_count,
        "sgpr_count": kernel.sgpr_count,
        "diagnosis": _short_diagnosis(kernel.diagnose(cu_count)),
    }
    metrics = {
        "mean_occupancy_per_cu": kernel.mean_occupancy_per_cu,
        "simd_utilization": kernel.simd_utilization,
        "vmem_latency_cycles": kernel.vmem_latency_cycles,
        "l2_hit_rate_pct": kernel.l2_hit_rate_pct,
        "serialized_atomic_ratio": kernel.serialized_atomic_ratio,
        "hbm_read_kb": kernel.counters.get("FETCH_SIZE"),
        "hbm_write_kb": kernel.counters.get("WRITE_SIZE"),
    }
    record["metrics"] = {key: value for key, value in metrics.items() if value is not None}
    return record


def _compact_kernel_summaries(
    kernels: list[KernelPMC], cu_count: int, *, limit: int | None = None
) -> list[dict]:
    """Aggregate dispatch-level PMC into a small, prompt-safe hot-kernel list."""
    max_items = limit or _max_summary_kernels()
    grouped: dict[str, dict] = {}
    for kernel in kernels:
        item = grouped.setdefault(
            kernel.kernel_name,
            {
                "kernel": kernel,
                "n_dispatches": 0,
                "total_duration_ns": 0,
                "counters": {},
                "counter_weights": {},
            },
        )
        item["n_dispatches"] += 1
        item["total_duration_ns"] += kernel.duration_ns or 0
        for counter, value in kernel.counters.items():
            weight = (kernel.duration_ns or 1) if counter in _NON_ADDITIVE_COUNTERS else 1
            item["counters"][counter] = item["counters"].get(counter, 0) + value * weight
            item["counter_weights"][counter] = (
                item["counter_weights"].get(counter, 0) + weight
            )
        if (kernel.duration_ns or 0) > (item["kernel"].duration_ns or 0):
            item["kernel"] = kernel

    records = []
    for name, item in grouped.items():
        representative: KernelPMC = item["kernel"]
        counters = {
            counter: (
                value / item["counter_weights"][counter]
                if counter in _NON_ADDITIVE_COUNTERS
                else value
            )
            for counter, value in item["counters"].items()
        }
        aggregate = KernelPMC(
            kernel_name=name,
            counters=counters,
            grid_size=representative.grid_size,
            workgroup_size=representative.workgroup_size,
            start_timestamp_ns=0,
            end_timestamp_ns=item["total_duration_ns"] or None,
            dispatch_id=representative.dispatch_id,
            lds_block_size=representative.lds_block_size,
            scratch_size=representative.scratch_size,
            vgpr_count=representative.vgpr_count,
            accum_vgpr_count=representative.accum_vgpr_count,
            sgpr_count=representative.sgpr_count,
        )
        record = _kernel_summary_record(aggregate, cu_count)
        n_dispatches = item["n_dispatches"]
        total_duration_ns = item["total_duration_ns"]
        record.update(
            {
                "n_dispatches": n_dispatches,
                "total_duration_ns": total_duration_ns,
                "avg_duration_ns": (
                    total_duration_ns / n_dispatches if n_dispatches else None
                ),
                "representative_dispatch_id": representative.dispatch_id,
            }
        )
        records.append(record)

    records.sort(key=lambda row: row.get("total_duration_ns") or 0, reverse=True)
    return records[:max_items]


def _merge_full_pass_kernels(pass_results: list[dict], cu_count: int) -> list[dict]:
    """Merge counter-only passes for analysis without hiding raw pass evidence.

    Each profiler pass replays the workload, so dispatch IDs and timestamps are
    not comparable across passes.  Kernel name plus occurrence order is stable
    for deterministic drivers and lets the tuning loop consume all counter
    blocks together while ``passes``/``kernels`` retain the unmerged evidence.
    """
    merged: dict[tuple[str, int], dict] = {}
    for pass_result in pass_results:
        occurrences: dict[str, int] = {}
        pass_id = str(pass_result.get("pass_id", ""))
        for kernel in pass_result.get("kernels", []):
            name = str(kernel.get("name", ""))
            occurrence = occurrences.get(name, 0)
            occurrences[name] = occurrence + 1
            key = (name, occurrence)
            item = merged.setdefault(
                key,
                {
                    "name": name,
                    "counters": {},
                    "workgroups": kernel.get("workgroups"),
                    "grid_size": kernel.get("grid_size"),
                    "workgroup_size": kernel.get("workgroup_size"),
                    "lds_block_size": kernel.get("lds_block_size", 0),
                    "scratch_size": kernel.get("scratch_size", 0),
                    "vgpr_count": kernel.get("vgpr_count", 0),
                    "accum_vgpr_count": kernel.get("accum_vgpr_count", 0),
                    "sgpr_count": kernel.get("sgpr_count", 0),
                    "pass_ids": [],
                    "duration_ns_by_pass": {},
                },
            )
            item["counters"].update(kernel.get("counters") or {})
            item["pass_ids"].append(pass_id)
            item["duration_ns_by_pass"][pass_id] = kernel.get("duration_ns")

    analyses = []
    for item in merged.values():
        kernel = KernelPMC(
            kernel_name=item["name"],
            counters=item["counters"],
            grid_size=int(item.get("grid_size") or 0),
            workgroup_size=int(item.get("workgroup_size") or 0),
            lds_block_size=int(item.get("lds_block_size") or 0),
            scratch_size=int(item.get("scratch_size") or 0),
            vgpr_count=int(item.get("vgpr_count") or 0),
            accum_vgpr_count=int(item.get("accum_vgpr_count") or 0),
            sgpr_count=int(item.get("sgpr_count") or 0),
        )
        record = {
                **item,
                "wait_mfma_ratio": round(kernel.wait_mfma_ratio, 2),
                "mfma_busy_pct": (
                    round(kernel.mfma_busy_pct, 2)
                    if kernel.mfma_busy_pct is not None else None
                ),
                "lds_bank_conflict_pct": (
                    round(kernel.lds_bank_conflict_pct, 2)
                    if kernel.lds_bank_conflict_pct is not None else None
                ),
                "diagnosis": _short_diagnosis(kernel.diagnose(cu_count)),
                "metrics": _kernel_summary_record(kernel, cu_count)["metrics"],
            }
        # Derived traffic counters are replayed independently. Convert each with
        # its own pass duration, then add the rates only as an explicit estimate.
        read_kb = kernel.counters.get("FETCH_SIZE")
        write_kb = kernel.counters.get("WRITE_SIZE")
        read_ns = item["duration_ns_by_pass"].get("hbm_read")
        write_ns = item["duration_ns_by_pass"].get("hbm_write")
        read_gbps = float(read_kb) * 1024.0 / read_ns if read_kb is not None and read_ns else None
        write_gbps = (
            float(write_kb) * 1024.0 / write_ns if write_kb is not None and write_ns else None
        )
        if read_gbps is not None:
            record["metrics"]["hbm_read_gbps"] = round(read_gbps, 3)
        if write_gbps is not None:
            record["metrics"]["hbm_write_gbps"] = round(write_gbps, 3)
        if read_gbps is not None and write_gbps is not None:
            record["metrics"]["approx_hbm_tbs"] = round(
                (read_gbps + write_gbps) / 1000.0, 6
            )
        analyses.append(record)
    return analyses


async def profile_pmc(
    driver_script: str,
    driver_args: list[str] | None = None,
    counters: list[str] | None = None,
    counter_set: str = "standard",
    kernel_filter: str | None = None,
    timeout_sec: int = 300,
    cu_count: int = DEFAULT_CU_COUNT,
    execution_mode: str = "host",
    environment: dict[str, str] | None = None,
) -> dict:
    """Collect hardware performance counters via rocprofv3.

    Args:
        driver_script: Path to Python driver that invokes the kernel.
        driver_args: Additional arguments for the driver.
        counters: Explicit counter list. Overrides counter_set if provided.
        counter_set: Named counter set such as "standard", "full", "memory",
            "compute", "lds", "waves", "tcc_cache", or "tcc_dram".
        kernel_filter: If set, only return data for kernels matching this substring.
        timeout_sec: Maximum runtime.
        execution_mode: ``host`` launches rocprofv3 locally. ``harness``
            invokes the driver with the ``KERNEL_FORGE_PMC_*`` contract so it
            can run the profiler in the environment that owns the GPU process.
        environment: Workload-specific variables required by the driver. They
            augment, but cannot remove, the host environment.

    Returns:
        Dict with: kernels (list of KernelPMC summaries), raw_csv_path, message.
    """
    if execution_mode not in _PROFILE_EXECUTION_MODES:
        return {
            "success": False,
            "message": (
                f"Unknown PMC execution mode {execution_mode!r}; available "
                f"modes: {', '.join(sorted(_PROFILE_EXECUTION_MODES))}"
            ),
        }
    if counters is None and counter_set == "full":
        pass_results = []
        all_kernels = []
        raw_csv_paths = []
        for pass_id, pass_counters in FULL_COUNTER_PASSES.items():
            result = await profile_pmc(
                driver_script=driver_script,
                driver_args=driver_args,
                counters=pass_counters,
                kernel_filter=kernel_filter,
                timeout_sec=timeout_sec,
                cu_count=cu_count,
                execution_mode=execution_mode,
                environment=environment,
            )
            pass_results.append(
                {
                    "pass_id": pass_id,
                    "requested_counters": list(pass_counters),
                    **result,
                }
            )
            if not result.get("success"):
                return {
                    "success": False,
                    "failed_pass": pass_id,
                    "passes": pass_results,
                    "message": (
                        f"Full PMC pass {pass_id!r} failed: "
                        f"{result.get('message', '')}"
                    ),
                }
            for kernel in result.get("kernels", []):
                all_kernels.append({**kernel, "pass_id": pass_id})
            raw_csv_paths.append(result["raw_csv_path"])
        return {
            "success": True,
            "n_kernels": len(all_kernels),
            "kernels": all_kernels,
            "analysis_kernels": _merge_full_pass_kernels(
                pass_results, cu_count
            ),
            "passes": pass_results,
            "requested_counters": COUNTER_SETS["full"],
            "actual_counters": sorted(
                {
                    counter
                    for result in pass_results
                    for counter in result.get("actual_counters", [])
                }
            ),
            "raw_csv_path": raw_csv_paths[0],
            "raw_csv_paths": raw_csv_paths,
            "message": (
                f"Full PMC collected {len(COUNTER_SETS['full'])} counters "
                f"in {len(pass_results)} hardware-compatible passes"
            ),
        }
    selected_counters = list(
        counters
        if counters is not None
        else COUNTER_SETS.get(counter_set, COUNTER_SETS["standard"])
    )

    outdir = tempfile.mkdtemp(prefix=f"pmc_{int(time.time())}_")
    # The profiler runs from ``outdir`` (see below), so a relative driver path
    # must be resolved against the caller's working directory first.
    driver_script = os.path.abspath(driver_script)

    process_env = dict(os.environ) if environment or execution_mode == "harness" else None
    if process_env is not None and environment:
        process_env.update({str(key): str(value) for key, value in environment.items()})

    if execution_mode == "harness":
        cmd = [sys.executable, driver_script] + (driver_args or [])
        assert process_env is not None
        process_env.update(
            {
                PMC_HARNESS_ENV: "1",
                PMC_HARNESS_OUTPUT_DIR_ENV: outdir,
                PMC_HARNESS_COUNTERS_ENV: json.dumps(selected_counters),
                PMC_HARNESS_OUTPUT_FORMAT_ENV: "csv",
            }
        )
    else:
        rocm_bin = _framework_rocm_bin()
        if rocm_bin is not None:
            process_env = process_env or dict(os.environ)
            process_env["PATH"] = os.pathsep.join(
                filter(None, [rocm_bin, process_env.get("PATH")])
            )
        cmd = [
            "rocprofv3",
            "--pmc", *selected_counters,
            "-d", outdir,
            "--output-format", "csv",
            "--",
            sys.executable, driver_script,
        ] + (driver_args or [])

    try:
        # rocprofv3 writes scratch state (``.rocprofv3/*counter_values.dat``)
        # relative to its working directory. Inheriting the campaign's cwd put
        # it inside the git workspace, where the patch-only clean-tree gate then
        # rejected every agent turn after the LLM call was already paid for.
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=process_env,
            cwd=outdir,
        )
    except OSError as exc:
        producer = "PMC harness" if execution_mode == "harness" else "rocprofv3"
        return {"success": False, "message": f"Failed to launch {producer}: {exc}"}
    try:
        _stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
    except asyncio.TimeoutError:
        proc.kill()
        return {"success": False, "message": f"TIMEOUT after {timeout_sec}s"}

    stderr_text = stderr.decode(errors="replace")

    if proc.returncode != 0:
        producer = "PMC harness" if execution_mode == "harness" else "rocprofv3"
        return {
            "success": False,
            "message": f"{producer} FAILED (exit {proc.returncode})",
            "output": stderr_text[-2000:],
        }

    # Find CSV output
    csv_files = glob.glob(os.path.join(outdir, "*.csv"))
    if not csv_files:
        # Try pftrace format
        csv_files = glob.glob(os.path.join(outdir, "**/*.csv"), recursive=True)

    if not csv_files:
        producer = "PMC harness" if execution_mode == "harness" else "rocprofv3"
        return {
            "success": False,
            "message": f"{producer} produced no CSV output in {outdir}",
            "output": stderr_text[-1000:],
        }

    # Parse only dispatch-bearing files. rocprofv3 1.1 places agent_info.csv
    # beside counter output; device metadata is not PMC evidence.
    all_kernels: list[KernelPMC] = []
    dispatch_csv_files: list[str] = []
    for csv_path in csv_files:
        try:
            parsed = parse_rocprofv3_csv(csv_path)
            if parsed:
                dispatch_csv_files.append(csv_path)
                all_kernels.extend(parsed)
        except (OSError, TypeError, ValueError) as e:
            return {
                "success": False,
                "message": f"CSV parse error: {e}",
            }

    # Filter if requested
    if kernel_filter:
        all_kernels = [k for k in all_kernels if kernel_filter in k.kernel_name]

    if not all_kernels:
        return {
            "success": False,
            "message": f"No kernel dispatches found{' matching ' + kernel_filter if kernel_filter else ''}",
        }

    actual_counters = sorted(
        {counter for kernel in all_kernels for counter in kernel.counters}
    )
    missing_counters = sorted(set(selected_counters) - set(actual_counters))
    if missing_counters:
        return {
            "success": False,
            "requested_counters": selected_counters,
            "actual_counters": actual_counters,
            "missing_counters": missing_counters,
            "message": "Profiler output is missing requested counters: "
            + ", ".join(missing_counters),
        }

    # Build a compact prompt-safe hot-kernel summary.  The raw dispatch-level
    # evidence stays in raw_csv_path; returning every dispatch can be megabytes
    # for attention sweeps and burns agent context without adding decisions.
    compact_kernels = _compact_kernel_summaries(all_kernels, cu_count)
    hot_names = ", ".join(k["name"] for k in compact_kernels[:3])

    return {
        "success": True,
        "compact": True,
        "n_dispatches": len(all_kernels),
        "n_kernels": len(compact_kernels),
        "requested_counters": selected_counters,
        "actual_counters": actual_counters,
        "kernels": compact_kernels,
        "raw_csv_path": dispatch_csv_files[0],
        "raw_csv_paths": dispatch_csv_files,
        "message": (
            f"PMC collected {len(all_kernels)} dispatch(es), returned "
            f"{len(compact_kernels)} compact hot-kernel summary item(s). "
            f"Raw CSV: {dispatch_csv_files[0]}. Hot: {hot_names}"
        ),
    }
