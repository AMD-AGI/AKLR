# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compact architect-side roofline gap distribution.

This module is intentionally deterministic and small.  It does not replace
profiling; it turns the task's already-known roofline / PMC / first-principles
facts into the short distribution the architect should hand to a patch author.
When the task is missing numbers, the distribution says exactly which counters
are missing instead of inventing a roofline.
"""

from __future__ import annotations

import re
from typing import Any

_MB_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*MB\b", re.IGNORECASE)
_US_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(?:us|µs)\b", re.IGNORECASE)


def _one_line(value: Any, *, limit: int = 180) -> str:
    text = " ".join(str(value).strip().split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _numbers(regex: re.Pattern[str], text: str) -> list[float]:
    return [float(match.group(1)) for match in regex.finditer(text or "")]


def _pct(value: float) -> str:
    return f"{value * 100:.0f}%"


def _explicitly_deprioritized(text: str) -> bool:
    lowered = text.lower()
    return any(
        marker in lowered
        for marker in (
            "not p0",
            "not the p0",
            "not primary",
            "not the primary",
            "unchanged",
            "deprioritized",
            "closed",
        )
    )


def _roofline_frac(roofline: dict[str, Any]) -> float | None:
    for key in ("roofline_frac", "frac"):
        value = roofline.get(key)
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
    value = roofline.get("pct_maf") or roofline.get("pct")
    if isinstance(value, (int, float)) and value > 0:
        return float(value) / 100.0 if value > 1.0 else float(value)
    if isinstance(value, str):
        match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*%?", value)
        if match:
            raw = float(match.group(1))
            return raw / 100.0 if raw > 1.0 else raw
    return None


def _shape_scope(task: dict[str, Any]) -> str:
    shapes = task.get("shapes")
    if not isinstance(shapes, dict):
        return "unknown"
    primary = shapes.get("primary")
    seqs: list[str] = []
    for key in ("production", "scaling", "stress_report_only"):
        values = shapes.get(key)
        if isinstance(values, list):
            for item in values:
                if isinstance(item, dict) and "seq" in item:
                    seqs.append(str(item["seq"]))
                elif isinstance(item, dict) and "M" in item:
                    seqs.append(str(item["M"]))
    production_seq = shapes.get("production_seq")
    if isinstance(production_seq, list):
        seqs.extend(str(item) for item in production_seq)
    if primary and seqs:
        return f"primary={primary}; sweep seq/M={','.join(seqs)}"
    if primary:
        return f"primary={primary}"
    if seqs:
        return f"sweep seq/M={','.join(seqs)}"
    return "unknown"


def _contract_axes(contract: dict[str, Any]) -> list[tuple[str, str, str]]:
    axes: list[tuple[str, str, str]] = []
    traffic_total_mb: float | None = None
    current_us: float | None = None

    current_text = str(contract.get("current_best") or "")
    us_values = _numbers(_US_RE, current_text)
    if us_values:
        current_us = us_values[0]

    traffic_text = str(contract.get("traffic_gap") or "")
    mb_values = _numbers(_MB_RE, traffic_text)
    if mb_values:
        traffic_total_mb = mb_values[0]
    if len(mb_values) >= 2 and mb_values[0] > 0:
        removable = max(0.0, (mb_values[0] - mb_values[1]) / mb_values[0])
        axes.append(
            (
                f"P0 HBM/requested traffic: ~{_pct(removable)} removable bytes",
                "reduce requested HBM bytes or fuse away passes",
                _one_line(traffic_text),
            )
        )
    elif traffic_text:
        axes.append(
            (
                "P0 HBM/requested traffic: share unknown",
                "measure FETCH_SIZE+WRITE_SIZE and reduce bytes",
                _one_line(traffic_text),
            )
        )

    partial_text = str(contract.get("partial_handoff") or "")
    partial_mb = _numbers(_MB_RE, partial_text)
    if partial_text:
        share = ""
        numerator = partial_mb[-1] if partial_mb else None
        if traffic_total_mb and numerator:
            share = f"~{_pct(numerator / traffic_total_mb)} of requested bytes; "
        if _explicitly_deprioritized(partial_text):
            axes.append(
                (
                    f"P2 partial/reducer handoff: {share}measured non-primary",
                    "do not target without new critical-path evidence",
                    _one_line(partial_text),
                )
            )
        else:
            axes.append(
                (
                    f"P1 partial/reducer handoff: {share}high-priority traffic",
                    "reduce partial records/LSE handoff or graph node count",
                    _one_line(partial_text),
                )
            )

    compute_text = str(contract.get("useful_compute_floor") or "")
    compute_us = _numbers(_US_RE, compute_text)
    if compute_text:
        share = ""
        if current_us and compute_us:
            share = f"~{_pct(compute_us[0] / current_us)} of current wall; "
        axes.append(
            (
                f"P2 useful compute/MFMA: {share}not the primary gap",
                "do not spend rounds on pure MFMA/scalar cleanup unless PMC changes",
                _one_line(compute_text),
            )
        )

    return axes


def build_roofline_gap_distribution(task: dict[str, Any], *, gpu_target: str = "") -> str:
    """Build the architect memo injected before a patch author sees the task.

    Output is compact Markdown so it can be placed directly in the model prompt.
    It is deliberately conservative: it reports computed percentages only from
    explicit task facts, otherwise it asks for the missing counters.
    """
    lines = [
        "## Architect roofline gap distribution",
        f"Scope: {_shape_scope(task)}",
        f"Hardware: {gpu_target or task.get('gpu_target') or 'unknown'}; use achievable/MAF roofline, not spec peak.",
    ]

    axes: list[tuple[str, str, str]] = []
    try:
        from kernel_agents.pipeline.kernel_roofline import analyze_kernel_task

        assessment = analyze_kernel_task(task, gpu_target=gpu_target)
    except (TypeError, ValueError):
        assessment = {}
    efficiency = assessment.get("efficiency")
    if isinstance(efficiency, (int, float)) and efficiency > 0:
        gap = max(0.0, 1.0 - efficiency)
        bound = assessment.get("engineering_bound_us")
        measured = (assessment.get("measurement") or {}).get("us")
        target = assessment.get("target_fraction")
        target_latency = assessment.get("target_latency_us")
        target_suffix = ""
        target_evidence = ""
        if (
            isinstance(measured, (int, float))
            and isinstance(target, (int, float))
            and isinstance(target_latency, (int, float))
        ):
            acceptance_gap = max(0.0, measured - target_latency)
            if acceptance_gap > 0:
                target_suffix = (
                    f"; acceptance gap {acceptance_gap:.3f} us to {_pct(target)}"
                )
            else:
                target_suffix = f"; {_pct(target)} acceptance target met"
            target_evidence = f"; target={target_latency:.3f} us"
        label = (
            "engineering roofline gap"
            if assessment.get("acceptance_ready")
            else "provisional roofline ratio"
        )
        axes.append(
            (
                f"P0 {label}: current {_pct(efficiency)}, gap {_pct(gap)}{target_suffix}",
                "reduce the largest measured critical-path term",
                (f"{measured:.3f} us measured / {bound:.3f} us bound; "
                f"domain={assessment.get('timing_domain')}; "
                f"evidence={assessment.get('evidence_level')}{target_evidence}"),
            )
        )
    for index, gap in enumerate(assessment.get("gap_distribution") or [], start=1):
        gap_us = gap.get("gap_us")
        share = gap.get("share")
        if not isinstance(gap_us, (int, float)) or gap_us <= 0:
            continue
        share_text = f", {_pct(share)} of gap" if isinstance(share, (int, float)) else ""
        axes.append(
            (
                f"P{index} {gap.get('name')}: {gap_us:.3f} us{share_text}",
                f"reduce the measured {gap.get('name')} critical path",
                _one_line(gap.get("evidence") or "stage measured_us minus stage bound_us"),
            )
        )
    for stage in assessment.get("stages") or []:
        coverage = stage.get("cu_coverage")
        if isinstance(coverage, (int, float)) and coverage < 1.0:
            axes.append(
                (
                    f"P1 device coverage: {_pct(coverage)} ({stage.get('workgroups')} workgroups)",
                    "increase useful producer parallelism without inflating reducer traffic",
                    f"{stage.get('name')}; this is CTA/CU coverage, not wave occupancy",
                )
            )
    roofline = task.get("roofline")
    if isinstance(roofline, dict) and not isinstance(efficiency, (int, float)):
        frac = _roofline_frac(roofline)
        bound = str(roofline.get("bound") or "unknown")
        if frac:
            gap = max(0.0, 1.0 - frac)
            axes.append(
                (
                    f"P0 {bound} roofline gap: current {_pct(frac)}, gap {_pct(gap)}",
                    "choose a lever that moves the measured roofline numerator",
                    _one_line(roofline),
                )
            )
        else:
            axes.append(
                (
                    f"P0 {bound} roofline gap: fraction unknown",
                    "provide roofline_frac/pct_maf or measured flops+hbm_bytes+us",
                    _one_line(roofline),
                )
            )

    contract = task.get("roofline_gap_contract")
    if isinstance(contract, dict):
        axes.extend(_contract_axes(contract))
    first_principles = task.get("first_principles_target")
    if isinstance(first_principles, dict):
        nested = first_principles.get("roofline_gap_contract")
        if isinstance(nested, dict):
            axes.extend(_contract_axes(nested))

    if not axes:
        axes.append(
            (
                "P0 roofline gap: unknown",
                "first measure us + flops + HBM FETCH_SIZE/WRITE_SIZE or PMC stall split",
                "task did not provide roofline/PMC facts",
            )
        )

    lines.append("Distribution:")
    for title, lever, evidence in axes[:5]:
        lines.append(f"- {title}; lever: {lever}; evidence: {evidence}")
    lines.append(
        "Candidate rule: pick one P0/P1 axis and reduce a measurable term; "
        "reject generic tuning that does not move bytes, partials, producer "
        "parallelism, synchronization, MFMA utilization, or critical path."
    )
    return "\n".join(lines)
