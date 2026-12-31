# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Parser for rocprofv3 CSV output."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

# CU counts live in the knowledge base (pipeline.hardware), which the loop overrides with a
# real rocminfo probe. Re-exported here for back-compat with callers importing it from the parser.
from kernel_agents.pipeline.hardware import CU_COUNTS, DEFAULT_CU_COUNT  # noqa: F401
from kernel_agents.pipeline.roofline import concurrency_lever

# Below this fraction of CUs occupied, the kernel is launch-starved and occupancy is the
# top lever regardless of the wait/MFMA ratio (a memory-bound verdict would mislead the
# agent into vectorizing loads when it should be exposing parallelism).
OCCUPANCY_FLOOR = 0.5


@dataclass
class KernelPMC:
    """PMC counter data for a single kernel dispatch."""

    kernel_name: str
    counters: dict[str, int | float] = field(default_factory=dict)
    grid_size: int = 0          # total work-items in the dispatch (rocprofv3 Grid_Size)
    workgroup_size: int = 0     # work-items per workgroup (rocprofv3 Workgroup_Size)
    lds_block_size: int = 0
    scratch_size: int = 0
    vgpr_count: int = 0
    accum_vgpr_count: int = 0
    sgpr_count: int = 0
    start_timestamp_ns: int | None = None
    end_timestamp_ns: int | None = None
    dispatch_id: int | None = None

    @property
    def duration_ns(self) -> int | None:
        if self.start_timestamp_ns is None or self.end_timestamp_ns is None:
            return None
        if self.end_timestamp_ns < self.start_timestamp_ns:
            return None
        return self.end_timestamp_ns - self.start_timestamp_ns

    @property
    def workgroups(self) -> int | None:
        """Launched workgroup count (grid / workgroup), or None if the dispatch dims
        weren't captured. This is the occupancy signal for the launch-starvation verdict."""
        if self.grid_size > 0 and self.workgroup_size > 0:
            return self.grid_size // self.workgroup_size
        return None

    def occupancy_frac(self, cu_count: int = DEFAULT_CU_COUNT) -> float | None:
        """Fraction of CUs the launch can cover (workgroups / CU count), or None."""
        wg = self.workgroups
        if wg is None or cu_count <= 0:
            return None
        return wg / cu_count

    @property
    def mfma_count(self) -> int:
        """Total issued MFMA instructions across datatype variants.

        ``SQ_VALU_MFMA_BUSY_CYCLES`` is measured in cycles and
        ``SQ_INSTS_VALU_MFMA_MOPS_*`` is measured in matrix operations.  Neither
        has instruction-count units, so including them corrupts wait/MFMA and
        can turn a memory-bound result into a false compute-bound diagnosis.
        """
        return sum(
            v for k, v in self.counters.items()
            if k.upper().startswith("SQ_INSTS_VALU_MFMA_")
            and "_MOPS_" not in k.upper()
        )

    @property
    def vmem_count(self) -> int:
        return self.counters.get("SQ_INSTS_VMEM", 0)

    @property
    def wait_any(self) -> int:
        return self.counters.get("SQ_WAIT_INST_ANY", 0)

    @property
    def wait_lds(self) -> int:
        return self.counters.get("SQ_WAIT_INST_LDS", 0)

    @property
    def wait_mfma_ratio(self) -> float:
        """wait/MFMA ratio, or infinity when the kernel issues no MFMA.

        Infinity is a display value, not evidence that a non-MFMA kernel is
        memory-bound. Such kernels require other counter families.
        """
        mfma = self.mfma_count
        if mfma == 0:
            return float("inf")
        return self.wait_any / mfma

    @property
    def mfma_busy_pct(self) -> float | None:
        """MFMA busy cycles normalized to SQ busy SIMD cycles.

        rocprof reports ``SQ_BUSY_CU_CYCLES`` in quad-cycles while
        ``SQ_VALU_MFMA_BUSY_CYCLES`` uses per-SIMD cycles. Multiplying the
        former by four puts both aggregate counters in the same unit/domain.
        """
        busy_quad_cycles = self.counters.get("SQ_BUSY_CU_CYCLES", 0)
        mfma_cycles = self.counters.get("SQ_VALU_MFMA_BUSY_CYCLES", 0)
        if busy_quad_cycles <= 0:
            return None
        return 100.0 * mfma_cycles / (4.0 * busy_quad_cycles)

    @property
    def lds_bank_conflict_pct(self) -> float | None:
        """Bank-conflict stall cycles as a percentage of indexed LDS cycles."""
        indexed_cycles = self.counters.get("SQ_LDS_IDX_ACTIVE", 0)
        conflict_cycles = self.counters.get("SQ_LDS_BANK_CONFLICT", 0)
        if indexed_cycles <= 0:
            return None
        return 100.0 * conflict_cycles / indexed_cycles

    @property
    def mean_occupancy_per_cu(self) -> float | None:
        value = self.counters.get("MeanOccupancyPerCU")
        return float(value) if value is not None else None

    @property
    def simd_utilization(self) -> float | None:
        value = self.counters.get("SIMD_UTILIZATION")
        return float(value) if value is not None else None

    @property
    def vmem_latency_cycles(self) -> float | None:
        value = self.counters.get("VmemLatency")
        return float(value) if value is not None else None

    @property
    def l2_hit_rate_pct(self) -> float | None:
        hits = float(self.counters.get("TCC_HIT_sum", 0))
        misses = float(self.counters.get("TCC_MISS_sum", 0))
        requests = hits + misses
        if requests <= 0:
            return None
        return 100.0 * hits / requests

    @property
    def serialized_atomic_ratio(self) -> float | None:
        value = self.counters.get("SerializedAtomicRatio")
        return float(value) if value is not None else None

    def diagnose(self, cu_count: int = DEFAULT_CU_COUNT) -> str:
        """Bottleneck verdict. Occupancy is checked FIRST: a launch-starved kernel is
        occupancy-bound whatever the wait/MFMA ratio says, and for skinny-M decode GEMMs
        that is the constraint they actually hit first — so steering to it (expose
        parallelism) beats the memory-vs-compute axis."""
        occ = self.occupancy_frac(cu_count)
        if occ is not None and occ < OCCUPANCY_FLOOR:
            return (f"OCCUPANCY-BOUND ({self.workgroups} workgroups on {cu_count} CUs = "
                    f"{occ*100:.0f}%) — " + concurrency_lever(cu_count))
        mean_occ = self.mean_occupancy_per_cu
        simd_util = self.simd_utilization
        if mean_occ is not None and mean_occ < 0.5 and (
            simd_util is None or simd_util < 0.10
        ):
            detail = f"{mean_occ:.2f} mean waves/CU"
            if simd_util is not None:
                detail += f", SIMD utilization {simd_util * 100:.1f}%"
            return f"OCCUPANCY-BOUND ({detail})"

        lds_conflict = self.lds_bank_conflict_pct
        if lds_conflict is not None and lds_conflict >= 10.0:
            return f"LDS-BOUND ({lds_conflict:.1f}% bank-conflict/indexed cycles)"

        atomic_ratio = self.serialized_atomic_ratio
        if atomic_ratio is not None and atomic_ratio > 0.10:
            return f"ATOMIC-BOUND (serialized atomic ratio {atomic_ratio:.2f})"

        if self.mfma_count == 0:
            details = []
            if self.l2_hit_rate_pct is not None:
                details.append(f"L2 hit {self.l2_hit_rate_pct:.1f}%")
            if simd_util is not None:
                details.append(f"SIMD utilization {simd_util * 100:.1f}%")
            suffix = "; ".join(details) or "full PMC/ATT required"
            return f"LATENCY/CONTROL-BOUND (non-MFMA kernel; {suffix})"

        ratio = self.wait_mfma_ratio
        if ratio < 5:
            return "COMPUTE-BOUND (good MFMA utilization)"
        elif ratio < 10:
            return "BALANCED (some memory/LDS pressure)"
        else:
            return "MEMORY-BOUND (optimize data movement)"

    @property
    def diagnosis(self) -> str:
        """Occupancy-aware verdict at the default (knowledge-base) CU count."""
        return self.diagnose()

    def summary(self) -> str:
        lines = [f"Kernel: {self.kernel_name}"]
        for k, v in sorted(self.counters.items()):
            lines.append(f"  {k}: {v:,}")
        if self.workgroups is not None:
            lines.append(f"  workgroups: {self.workgroups} "
                         f"({self.occupancy_frac()*100:.0f}% of {DEFAULT_CU_COUNT} CUs)")
        lines.append(f"  wait/MFMA ratio: {self.wait_mfma_ratio:.2f}")
        if self.mfma_busy_pct is not None:
            lines.append(f"  MFMA busy: {self.mfma_busy_pct:.2f}%")
        if self.lds_bank_conflict_pct is not None:
            lines.append(f"  LDS bank-conflict/indexed: {self.lds_bank_conflict_pct:.2f}%")
        lines.append(f"  Diagnosis: {self.diagnosis}")
        return "\n".join(lines)


def parse_rocprofv3_csv(csv_path: str | Path) -> list[KernelPMC]:
    """Parse rocprofv3 CSV output into structured KernelPMC objects.

    rocprofv3 CSV format varies by version. Common layouts:
    - Header row with counter names as columns
    - One row per kernel dispatch
    - KernelName column identifies the kernel
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"PMC CSV not found: {path}")

    with open(path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = set(reader.fieldnames or ())

    def _value(row, names, default=""):
        for name in names:
            if name in row:
                return row[name]
        return default

    def _integer(row, names):
        try:
            return int(float(_value(row, names, "0")))
        except (ValueError, TypeError):
            return 0

    def _counter_value(raw):
        """Keep fractional derived metrics while retaining exact integer counters."""
        try:
            value = float(raw)
        except (ValueError, TypeError):
            return None
        return int(value) if value.is_integer() else value

    def _metadata(row):
        return {
            "grid_size": _integer(row, ("Grid_Size", "GridSize", "grid_size")),
            "workgroup_size": _integer(
                row, ("Workgroup_Size", "WorkgroupSize", "workgroup_size")
            ),
            "start_timestamp_ns": _integer(
                row, ("Start_Timestamp", "StartTimestamp", "start_timestamp")
            ) or None,
            "end_timestamp_ns": _integer(
                row, ("End_Timestamp", "EndTimestamp", "end_timestamp")
            ) or None,
            "dispatch_id": _integer(
                row,
                ("Dispatch_ID", "Dispatch_Id", "DispatchId", "dispatch_id"),
            ) or None,
            "lds_block_size": _integer(
                row, ("LDS_Block_Size", "LDSBlockSize", "lds_block_size")
            ),
            "scratch_size": _integer(
                row, ("Scratch_Size", "ScratchSize", "scratch_size")
            ),
            "vgpr_count": _integer(row, ("VGPR_Count", "VGPRCount", "vgpr_count")),
            "accum_vgpr_count": _integer(
                row, ("Accum_VGPR_Count", "AccumVGPRCount", "accum_vgpr_count")
            ),
            "sgpr_count": _integer(row, ("SGPR_Count", "SGPRCount", "sgpr_count")),
        }

    # ROCm 7.2/rocprofv3 1.1 emits one row per (dispatch, counter).
    if {"Counter_Name", "Counter_Value"}.issubset(fieldnames):
        grouped: dict[tuple, KernelPMC] = {}
        for row in rows:
            kernel_name = _value(
                row, ("KernelName", "Kernel_Name", "kernel_name")
            )
            counter_name = row.get("Counter_Name", "")
            if not kernel_name or not counter_name:
                continue
            metadata = _metadata(row)
            key = (
                kernel_name,
                metadata["dispatch_id"],
                metadata["start_timestamp_ns"],
                metadata["end_timestamp_ns"],
                metadata["grid_size"],
                metadata["workgroup_size"],
            )
            kernel = grouped.setdefault(
                key,
                KernelPMC(kernel_name=kernel_name, **metadata),
            )
            value = _counter_value(row.get("Counter_Value", ""))
            if value is not None:
                kernel.counters[counter_name] = value
        return list(grouped.values())

    results = []
    for row in rows:
        kernel_name = ""
        kernel_name_column = ""
        for key in ("KernelName", "Kernel_Name", "kernel_name", "Name"):
            if key in row:
                kernel_name = row[key]
                kernel_name_column = key
                break
        if not kernel_name:
            continue
        if kernel_name_column == "Name" and not any(
            name in row
            for name in (
                "Dispatch_ID", "Dispatch_Id", "DispatchId", "dispatch_id",
                "Grid_Size", "GridSize", "grid_size",
                "Start_Timestamp", "StartTimestamp", "start_timestamp",
            )
        ):
            continue

        metadata = _metadata(row)
        skip_cols = {
            "KernelName", "Kernel_Name", "kernel_name", "Name",
            "gpu-id", "GPU_ID", "queue-id", "queue-pos",
            "pid", "tid", "Index", "Dispatch_ID", "Dispatch_Id",
            "Start_Timestamp", "StartTimestamp", "start_timestamp",
            "End_Timestamp", "EndTimestamp", "end_timestamp",
            "Correlation_ID", "Correlation_Id",
            "Grid_Size", "GridSize", "grid_size",
            "Workgroup_Size", "WorkgroupSize", "workgroup_size",
            "LDS_Block_Size", "Scratch_Size", "VGPR_Count", "Accum_VGPR_Count",
            "SGPR_Count",
        }
        counters = {}
        for key, val in row.items():
            if key in skip_cols:
                continue
            value = _counter_value(val)
            if value is not None:
                counters[key] = value

        if counters or metadata["grid_size"]:
            results.append(
                KernelPMC(
                    kernel_name=kernel_name,
                    counters=counters,
                    **metadata,
                )
            )

    return results
