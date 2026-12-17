# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Report Generator — produce final optimization reports.

After all phases complete, generates a comprehensive report:
  - Executive summary (goal, result, speedup)
  - Baseline comparison table
  - Iteration history with decisions
  - PMC analysis summary
  - Configuration comparison
  - Lessons learned (auto-extracted)
  - Recommendations for future work
"""

from __future__ import annotations

from datetime import datetime, timezone

from kernel_agents.infra.result_analyzer import AnalysisReport, BenchmarkResult
from kernel_agents.tracker.schema import Experiment


class ReportGenerator:
    """Generate markdown reports from experiment data.

    Usage:
        gen = ReportGenerator()
        report_md = gen.generate(experiment, baselines, task_yaml)
        Path("report.md").write_text(report_md)
    """

    def generate(
        self,
        experiment: Experiment | None = None,
        baselines: list[BenchmarkResult] | None = None,
        task_description: str = "",
        analysis: AnalysisReport | None = None,
        lessons: list[str] | None = None,
    ) -> str:
        """Generate a complete optimization report."""
        lines = [
            "# Kernel Optimization Report",
            "",
            f"**Generated**: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}",
            f"**Task**: {task_description or (experiment.description if experiment else 'N/A')}",
            "",
        ]

        # Executive summary
        lines.extend(self._executive_summary(experiment, baselines))

        # Baseline comparison
        if baselines:
            lines.extend(self._baseline_table(baselines))

        # Iteration history
        if experiment and experiment.iterations:
            lines.extend(self._iteration_history(experiment))

        # Analysis results
        if analysis:
            lines.extend(self._analysis_section(analysis))

        # Lessons learned
        if lessons:
            lines.append("## Lessons Learned")
            lines.append("")
            for lesson in lessons:
                lines.append(f"- {lesson}")
            lines.append("")

        # Recommendations
        lines.extend(self._recommendations(experiment, baselines))

        return "\n".join(lines)

    def _executive_summary(
        self,
        experiment: Experiment | None,
        baselines: list[BenchmarkResult] | None,
    ) -> list[str]:
        lines = ["## Executive Summary", ""]

        if experiment:
            best = experiment.best_iteration()
            if best and best.wall_ms:
                baseline = experiment.effective_baseline_ms()
                status = "GREEN" if experiment.is_gate_met() else (
                    "YELLOW" if baseline and best.wall_ms < baseline else "RED"
                )
                lines.append(f"**Status**: {status}")
                lines.append(f"**Best result**: {best.wall_ms:.3f} ms (iteration {best.iteration_id})")
                speedup = experiment.speedup_vs_baseline()
                if speedup:
                    anchor = "baseline" if experiment.baseline_wall_ms is not None else "first iteration"
                    lines.append(f"**Speedup vs {anchor}**: {speedup:.3f}×")
                if experiment.target_wall_ms:
                    lines.append(f"**Target**: {experiment.target_wall_ms} ms {'(MET)' if experiment.is_gate_met() else '(NOT MET)'}")
                lines.append(f"**Iterations**: {len(experiment.iterations)}")
                lines.append("")
        elif baselines:
            best = max(baselines, key=lambda b: b.tflops or 0)
            if best.tflops:
                lines.append(f"**Best baseline**: {best.name} @ {best.tflops:.1f} TFLOPS")
                lines.append(f"**1.2× target**: {best.tflops * 1.2:.1f} TFLOPS")
                lines.append("")

        return lines

    def _baseline_table(self, baselines: list[BenchmarkResult]) -> list[str]:
        lines = [
            "## Baseline Comparison",
            "",
            "| Benchmark | TFLOPS | wall_ms | BW (GB/s) | Sparse TFLOPS |",
            "|-----------|--------|---------|-----------|---------------|",
        ]
        for b in baselines:
            tflops = f"{b.tflops:.1f}" if b.tflops else "—"
            wall = f"{b.wall_ms:.3f}" if b.wall_ms else "—"
            bw = f"{b.bandwidth_gbs:.1f}" if b.bandwidth_gbs else "—"
            sparse = f"{b.tflops_sparse:.1f}" if b.tflops_sparse else "—"
            lines.append(f"| {b.name} | {tflops} | {wall} | {bw} | {sparse} |")
        lines.append("")
        return lines

    def _iteration_history(self, experiment: Experiment) -> list[str]:
        lines = [
            "## Iteration History",
            "",
            experiment.summary_table(),
            "",
        ]
        return lines

    def _analysis_section(self, analysis: AnalysisReport) -> list[str]:
        lines = ["## PMC Analysis", ""]
        if analysis.recommendation:
            lines.append(analysis.recommendation)
            lines.append("")
        return lines

    def _recommendations(
        self,
        experiment: Experiment | None,
        baselines: list[BenchmarkResult] | None,
    ) -> list[str]:
        lines = ["## Recommendations", ""]

        if experiment and experiment.is_plateaued():
            lines.append("The optimization has **plateaued**. Consider:")
            lines.append("1. Switch to a different kernel backend (HIP, FlyDSL, Triton)")
            lines.append("2. Try hybrid approach (different backend per stage)")
            lines.append("3. Look for module-level optimizations outside the kernel")
            lines.append("4. Profile with PMC to identify new bottleneck class")
        elif experiment and experiment.is_gate_met():
            lines.append("The performance **gate is met**. To go further:")
            lines.append("1. Test with realistic sparsity patterns (not just random)")
            lines.append("2. Validate across different seq_len values")
            lines.append("3. Profile for remaining inefficiencies")
        else:
            lines.append("1. Run parameter sweep on tile sizes and pipeline depth")
            lines.append("2. Profile with rocprofv3 PMC to classify bottleneck")
            lines.append("3. Consider quantization fusion to reduce memory traffic")

        lines.append("")
        return lines
