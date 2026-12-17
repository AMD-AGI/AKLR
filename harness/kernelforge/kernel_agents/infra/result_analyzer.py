# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Result Analyzer — parse benchmark output, log to tuning DB, decide next step.

This is the critical missing link. When a SLURM job finishes, the analyzer:
  1. Reads the job stdout/stderr
  2. Extracts benchmark numbers (TFLOPS, wall_ms, bandwidth)
  3. Logs results to the tuning DB
  4. Compares against targets
  5. Decides what to do next (sweep? structural opt? stop?)

Without this, the loop is broken — jobs run but nobody reads the output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class BenchmarkResult:
    """A single parsed benchmark result."""

    name: str                    # "sage_v1_dense", "sage_v1_sparse_50", etc.
    tflops: float | None = None
    wall_ms: float | None = None
    bandwidth_gbs: float | None = None
    arithmetic_intensity: float | None = None
    tflops_sparse: float | None = None

    # Sparsity stats (from n_repetitions mode)
    median_tflops: float | None = None
    q1_tflops: float | None = None
    q3_tflops: float | None = None
    median_latency_ms: float | None = None
    median_effective_tflops: float | None = None

    # Metadata
    batch: int = 0
    heads: int = 0
    seq_len: int = 0
    head_dim: int = 0
    block_sparsity: float | None = None

    def summary(self) -> str:
        parts = [f"{self.name}:"]
        if self.tflops is not None:
            parts.append(f"  {self.tflops:.1f} TFLOPS")
        if self.wall_ms is not None:
            parts.append(f"  {self.wall_ms:.3f} ms")
        if self.bandwidth_gbs is not None:
            parts.append(f"  {self.bandwidth_gbs:.1f} GB/s")
        if self.tflops_sparse is not None:
            parts.append(f"  {self.tflops_sparse:.1f} TFLOPS (sparse)")
        if self.median_tflops is not None:
            parts.append(f"  median={self.median_tflops:.1f} TFLOPS (Q1={self.q1_tflops:.1f}, Q3={self.q3_tflops:.1f})")
        if self.median_effective_tflops is not None:
            parts.append(f"  effective={self.median_effective_tflops:.1f} TFLOPS (sparse)")
        return "\n".join(parts)


@dataclass
class AnalysisReport:
    """Full analysis of benchmark results from a job."""

    job_id: str
    results: list[BenchmarkResult] = field(default_factory=list)
    best_tflops: float = 0.0
    best_name: str = ""
    comparison_table: str = ""
    recommendation: str = ""
    raw_output: str = ""

    def summary(self) -> str:
        lines = [f"# Benchmark Analysis — Job {self.job_id}", ""]

        if self.results:
            lines.append("## Results")
            lines.append("")
            lines.append("| Benchmark | TFLOPS | wall_ms | BW (GB/s) | Sparse TFLOPS |")
            lines.append("|-----------|--------|---------|-----------|---------------|")
            for r in self.results:
                tflops = f"{r.tflops:.1f}" if r.tflops is not None else "—"
                wall = f"{r.wall_ms:.3f}" if r.wall_ms is not None else "—"
                bw = f"{r.bandwidth_gbs:.1f}" if r.bandwidth_gbs is not None else "—"
                sparse = f"{r.tflops_sparse:.1f}" if r.tflops_sparse is not None else "—"
                lines.append(f"| {r.name} | {tflops} | {wall} | {bw} | {sparse} |")
            lines.append("")

        if self.best_name:
            lines.append(f"**Best**: {self.best_name} @ {self.best_tflops:.1f} TFLOPS")
            lines.append("")

        if self.recommendation:
            lines.append("## Recommendation")
            lines.append(self.recommendation)

        return "\n".join(lines)


class ResultAnalyzer:
    """Parse and analyze benchmark output from SLURM jobs.

    Usage:
        analyzer = ResultAnalyzer()
        report = analyzer.analyze_job_output(output_text, job_id="12485")
        print(report.summary())
    """

    def analyze_job_output(self, output: str, job_id: str = "") -> AnalysisReport:
        """Parse benchmark output and generate analysis report."""
        report = AnalysisReport(job_id=job_id, raw_output=output)

        # Split output by section markers
        sections = re.split(r"=== (.+?) ===", output)

        current_name = "unknown"
        for i, section in enumerate(sections):
            section = section.strip()
            if not section:
                continue

            # Check if this is a section header
            is_header = i > 0 and not section.startswith(
                ("Job", "Started", "GPU", "Finished")
            )
            if is_header and any(
                name in section for name in ("Sage", "Dense", "Sparse")
            ):
                current_name = self._normalize_name(section)
                continue

            # Parse benchmark data from section content
            result = self._parse_section(section, current_name)
            if result and (result.tflops is not None or result.wall_ms is not None or result.median_tflops is not None):
                report.results.append(result)

        # Find best result
        for r in report.results:
            tflops = r.tflops or r.median_tflops or 0
            if tflops > report.best_tflops:
                report.best_tflops = tflops
                report.best_name = r.name

        # Generate recommendation
        report.recommendation = self._generate_recommendation(report)

        return report

    def _normalize_name(self, raw: str) -> str:
        """Normalize section name."""
        raw = raw.strip()
        name_map = {
            "Sage v1 Dense": "sage_v1_dense",
            "Sage v1 Sparse 50%": "sage_v1_sparse_50",
            "Sage v1 Sparse 50% (20 reps)": "sage_v1_sparse_50_stats",
            "Sage v1 Dense seq=16384": "sage_v1_dense_16k",
        }
        for key, val in name_map.items():
            if key in raw:
                return val
        return raw.lower().replace(" ", "_")[:40]

    def _parse_section(self, text: str, name: str) -> BenchmarkResult | None:
        """Parse benchmark numbers from a section of output."""
        result = BenchmarkResult(name=name)

        # Parse triton benchmark table format:
        # "BATCH  HQ  HK  N_CTX_Q  N_CTX_K  time(ms)  throughput(TFLOPS)  ..."
        # "1      5   5   75600    75600     X.XXX     YYYY.YY             ..."
        lines = text.strip().splitlines()
        for i, line in enumerate(lines):
            # triton.testing prints header then data rows
            if "time(ms)" in line or "throughput(TFLOPS)" in line:
                # Next non-empty line should be data
                for j in range(i + 1, min(i + 5, len(lines))):
                    data_line = lines[j].strip()
                    if data_line and not data_line.startswith("-"):
                        values = data_line.split()
                        result = self._parse_triton_table_row(values, line, name)
                        if result:
                            return result

            # Parse n_repetitions summary format:
            # "block_sparsity=0.5, n_repetitions=20: median_TFLOPS=XXX.XXXX, ..."
            if "median_TFLOPS=" in line:
                result = self._parse_repetitions_line(line, name)
                if result:
                    return result

        return result if (result.tflops or result.wall_ms or result.median_tflops) else None

    def _parse_triton_table_row(self, values: list[str], header: str, name: str) -> BenchmarkResult | None:
        """Parse a data row from triton benchmark table."""
        result = BenchmarkResult(name=name)

        # Map header columns to indices
        headers = header.split()
        col_map = {h.strip(): i for i, h in enumerate(headers)}

        try:
            if "BATCH" in col_map and len(values) > col_map["BATCH"]:
                result.batch = int(float(values[col_map["BATCH"]]))
            if "HQ" in col_map and len(values) > col_map["HQ"]:
                result.heads = int(float(values[col_map["HQ"]]))
            if "N_CTX_Q" in col_map and len(values) > col_map["N_CTX_Q"]:
                result.seq_len = int(float(values[col_map["N_CTX_Q"]]))
            if "D_HEAD" in col_map and len(values) > col_map["D_HEAD"]:
                result.head_dim = int(float(values[col_map["D_HEAD"]]))

            if "time(ms)" in col_map and len(values) > col_map["time(ms)"]:
                result.wall_ms = float(values[col_map["time(ms)"]])
            if "throughput(TFLOPS)" in col_map and len(values) > col_map["throughput(TFLOPS)"]:
                result.tflops = float(values[col_map["throughput(TFLOPS)"]])
            if "bandwidth(GB/s)" in col_map and len(values) > col_map["bandwidth(GB/s)"]:
                result.bandwidth_gbs = float(values[col_map["bandwidth(GB/s)"]])
            if "throughput_sparse(TFLOPS)" in col_map and len(values) > col_map["throughput_sparse(TFLOPS)"]:
                result.tflops_sparse = float(values[col_map["throughput_sparse(TFLOPS)"]])
        except (ValueError, IndexError):
            pass

        return result

    def _parse_repetitions_line(self, line: str, name: str) -> BenchmarkResult | None:
        """Parse n_repetitions summary line."""
        result = BenchmarkResult(name=name)

        patterns = {
            "median_TFLOPS": "median_tflops",
            "Q1": "q1_tflops",
            "Q3": "q3_tflops",
            "median_latency_ms": "median_latency_ms",
            "median_effective_TFLOPS": "median_effective_tflops",
        }

        for pattern, attr in patterns.items():
            m = re.search(rf"{pattern}=([\d.]+)", line)
            if m:
                setattr(result, attr, float(m.group(1)))

        m = re.search(r"block_sparsity=([\d.]+)", line)
        if m:
            result.block_sparsity = float(m.group(1))

        return result

    def _generate_recommendation(self, report: AnalysisReport) -> str:
        """Generate next-step recommendation based on results."""
        if not report.results:
            return "No benchmark results parsed. Check job output for errors."

        lines = []

        # Compare dense vs sparse
        dense = next((r for r in report.results if "dense" in r.name and "16k" not in r.name), None)
        sparse = next((r for r in report.results if "sparse_50" in r.name and "stats" not in r.name), None)

        if dense and dense.tflops:
            lines.append(f"Sage v1 dense baseline: {dense.tflops:.1f} TFLOPS ({dense.wall_ms:.3f} ms)")
        if sparse and sparse.tflops:
            lines.append(f"Sage v1 sparse 50%: {sparse.tflops:.1f} TFLOPS ({sparse.wall_ms:.3f} ms)")

        # Calculate target
        if report.best_tflops > 0:
            target = report.best_tflops * 1.2
            lines.append(f"\nCurrent best: {report.best_tflops:.1f} TFLOPS ({report.best_name})")
            lines.append(f"1.2× target: {target:.1f} TFLOPS")

        lines.append("\nNext steps:")
        lines.append("1. Profile with rocprofv3 PMC to identify bottleneck (compute vs memory)")
        lines.append("2. Sweep: BLOCK_M ∈ {128, 256}, BLOCK_N ∈ {64, 128}, num_stages ∈ {2, 3, 5, 7}")
        lines.append("3. Test PRE_LOAD_V=True (currently False)")
        lines.append("4. Test waves_per_eu ∈ {1, 2, 3}")

        return "\n".join(lines)

    def analyze_csv(self, csv_path: str | Path) -> list[BenchmarkResult]:
        """Parse results from CSV files produced by bench_fav3_sage.py -o."""
        import csv
        path = Path(csv_path)
        if not path.exists():
            return []

        results = []
        with open(path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                result = BenchmarkResult(name=path.stem)
                for key, val in row.items():
                    try:
                        if "TFLOPS" in key:
                            result.tflops = float(val)
                        elif "latency" in key.lower() or "time" in key.lower():
                            result.wall_ms = float(val)
                        elif "GB/s" in key:
                            result.bandwidth_gbs = float(val)
                        elif "BATCH" in key:
                            result.batch = int(float(val))
                        elif "HQ" in key:
                            result.heads = int(float(val))
                        elif "N_CTX_Q" in key:
                            result.seq_len = int(float(val))
                    except (ValueError, TypeError):
                        pass
                results.append(result)

        return results
