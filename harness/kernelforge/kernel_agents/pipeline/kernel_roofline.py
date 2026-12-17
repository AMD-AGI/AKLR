# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Scope-aware roofline assessment for arbitrary kernel tasks.

The older :mod:`roofline` helpers are intentionally small GEMM calculators.
This module adds the missing orchestration layer: it builds a stage ledger,
keeps raw-kernel and graph timing domains separate, and refuses to promote an
incomplete physical diagnostic to an engineering acceptance roofline.
"""

from __future__ import annotations

import math
import re
from collections import OrderedDict
from typing import Any

from kernel_agents.pipeline.hardware import DEFAULT_CU_COUNT, cu_count_from_kb
from kernel_agents.pipeline.roofline import _DTYPE_BYTES, _peak_flops, arch_for

_NUMBER = r"([0-9]+(?:\.[0-9]+)?)"
_US = re.compile(_NUMBER + r"\s*-?\s*(?:us|µs)\b", re.IGNORECASE)


def _positive(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _primary_shape(task: dict[str, Any]) -> dict[str, Any]:
    shapes = task.get("shapes")
    if not isinstance(shapes, dict):
        return {}
    primary = shapes.get("primary")
    return primary if isinstance(primary, dict) else {}


def _dtype(task: dict[str, Any], model: dict[str, Any]) -> str:
    return str(model.get("dtype") or task.get("dtype") or "bf16").lower()


def _hardware(task: dict[str, Any], model: dict[str, Any], gpu_target: str) -> dict[str, Any]:
    arch = arch_for(gpu_target or str(task.get("gpu_target") or ""))
    supplied = model.get("hardware")
    supplied = supplied if isinstance(supplied, dict) else {}
    dtype = _dtype(task, model)
    dtype_bytes = _DTYPE_BYTES.get(dtype, 2.0)
    compute = _positive(supplied.get("compute_tflops"))
    hbm = _positive(supplied.get("hbm_tbs"))
    cache = _positive(supplied.get("cache_tbs") or supplied.get("l2_tbs"))
    used_default = compute is None or hbm is None
    if compute is None:
        compute = _peak_flops(arch, dtype_bytes) * arch.maf_flops_frac / 1e12
    if hbm is None:
        hbm = arch.hbm_tbs * arch.maf_bw_frac
    target = gpu_target or str(task.get("gpu_target") or "")
    return {
        "arch": arch.name,
        "cu_count": int(
            _positive(supplied.get("cu_count")) or cu_count_from_kb(target) or DEFAULT_CU_COUNT
        ),
        "compute_tflops": compute,
        "hbm_tbs": hbm,
        "cache_tbs": cache,
        "source": str(
            "mixed_with_maf_defaults"
            if used_default
            else (supplied.get("source") or "task_measured")
        ),
    }


def _contract(task: dict[str, Any]) -> dict[str, Any]:
    explicit = task.get("roofline")
    explicit = explicit if isinstance(explicit, dict) else {}
    bound = _positive(explicit.get("engineering_bound_us") or explicit.get("bound_us"))
    current = _positive(explicit.get("measured_us") or explicit.get("current_us"))
    domain = str(explicit.get("timing_domain") or "unknown")
    evidence = str(explicit.get("evidence") or "explicit_contract")
    calibration = explicit.get("calibration")
    calibration = calibration if isinstance(calibration, dict) else {}
    equation = str(calibration.get("equation") or "").strip()
    calibration_evidence = calibration.get("evidence")
    if isinstance(calibration_evidence, list):
        calibration_evidence = [str(item).strip() for item in calibration_evidence if str(item).strip()]
    elif calibration_evidence:
        calibration_evidence = [str(calibration_evidence).strip()]
    else:
        calibration_evidence = []

    contract = task.get("roofline_gap_contract")
    contract = contract if isinstance(contract, dict) else {}
    text = " ".join(str(contract.get(key) or "") for key in ("target", "current_best"))
    values = [float(m.group(1)) for m in _US.finditer(text)]
    if (bound is None or current is None) and "against" in text.lower() and len(values) >= 2:
        current = current or values[0]
        bound = bound or values[1]
        evidence = "parsed_contract_text"
    if bound is None:
        match = re.search(
            _NUMBER + r"\s*-?\s*(?:us|µs)?\s+engineering\s+bound",
            text,
            re.IGNORECASE,
        )
        if match:
            bound = float(match.group(1))
            evidence = "parsed_contract_text"
    if current is None:
        match = re.search(
            r"\b(?:accepted|current(?:\s+best)?)\b[^.;]*?" + _NUMBER + r"\s*(?:us|µs)\b",
            text,
            re.IGNORECASE,
        )
        if match:
            current = float(match.group(1))
            evidence = "parsed_contract_text"
    if domain == "unknown" and re.search(r"\braw\b", text, re.IGNORECASE):
        domain = "raw_kernel"
    raw_fraction = explicit.get("target_fraction")
    if raw_fraction is None:
        fraction = None
    else:
        fraction_text = str(raw_fraction).strip()
        is_percent = fraction_text.endswith("%")
        try:
            fraction = float(fraction_text[:-1] if is_percent else fraction_text)
        except (TypeError, ValueError) as exc:
            raise ValueError("roofline target_fraction must be numeric") from exc
        if not math.isfinite(fraction):
            raise ValueError("roofline target_fraction must be finite")
        if is_percent:
            fraction /= 100.0
    if fraction is None:
        match = re.search(_NUMBER + r"\s*%\s+of", text, re.IGNORECASE)
        fraction = float(match.group(1)) / 100.0 if match else None
    if fraction is not None and 1.0 < fraction <= 100.0:
        fraction /= 100.0
    if fraction is not None and not 0.0 < fraction <= 1.0:
        raise ValueError("roofline target_fraction must be in (0, 1] or a percentage <= 100")
    return {
        "engineering_bound_us": bound,
        "measured_us": current,
        "timing_domain": domain,
        "evidence": evidence,
        "calibration": {
            "equation": equation,
            "evidence": calibration_evidence,
        },
        "calibrated": bool(equation and calibration_evidence),
        "target_fraction": fraction or 0.85,
    }


def _benchmark_measurement(output: str, task: dict[str, Any]) -> dict[str, Any] | None:
    if not output:
        return None
    primary = _primary_shape(task)
    seq = primary.get("seq")
    backend = None
    backends = task.get("backends")
    if isinstance(backends, list) and backends:
        backend = str(backends[0])
    if seq is not None and backend:
        pattern = re.compile(
            rf"===\s*seq{int(seq)}(?:/\w+)?(?:(?!===).)*?\b{re.escape(backend)}="
            + _NUMBER
            + r"\s*(?:us|µs)",
            re.IGNORECASE | re.DOTALL,
        )
        match = pattern.search(output)
        if match:
            return {"us": float(match.group(1)), "source": f"benchmark_primary_seq{seq}"}
    for key, scale in (("median_us", 1.0), ("median_ms", 1000.0)):
        match = re.search(rf"\b{key}:\s*{_NUMBER}\b", output, re.IGNORECASE)
        if match:
            return {"us": float(match.group(1)) * scale, "source": key}
    return None


def _explicit_stages(model: dict[str, Any]) -> list[dict[str, Any]]:
    stages = model.get("stages")
    if not isinstance(stages, list):
        return []
    return [dict(stage) for stage in stages if isinstance(stage, dict)]


def _infer_stage(
    task: dict[str, Any], model: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[str]]:
    shape = _primary_shape(task)
    operation = str(task.get("operation") or "").lower()
    warnings: list[str] = []

    if all(_positive(shape.get(key)) for key in ("M", "N", "K")) and (
        "gemm" in operation or "matmul" in operation
    ):
        m, n, k = (int(shape[key]) for key in ("M", "N", "K"))
        dtype_bytes = _DTYPE_BYTES.get(_dtype(task, model), 2.0)
        stages = [
            {
                "name": "gemm",
                "flops": 2 * m * n * k,
                "hbm_bytes": n * k * dtype_bytes + m * k * dtype_bytes + m * n * 2,
                "hbm_byte_source": "analytic_compulsory",
            }
        ]
        return stages, warnings

    if "sparse_mla" in operation or "sparse mla" in operation:
        seq_value = _positive(shape.get("seq") or shape.get("tokens"))
        qk_value = _positive(shape.get("qk_head_dim"))
        if qk_value is None:
            nope = _positive(shape.get("q_nope_dim"))
            rope = _positive(shape.get("q_rope_dim"))
            qk_value = nope + rope if nope and rope else None
        heads_value = _positive(shape.get("heads"))
        dv_value = _positive(shape.get("v_head_dim"))
        topk_value = _positive(shape.get("topk"))
        if all((seq_value, heads_value, qk_value, dv_value, topk_value)):
            seq, heads, qk, dv, topk = (
                int(value) for value in (seq_value, heads_value, qk_value, dv_value, topk_value)
            )
            flops = 2 * seq * heads * topk * (qk + dv)
            q_bytes = _positive(model.get("q_bytes")) or 2.0
            kv_bytes = _DTYPE_BYTES.get(_dtype(task, model), 2.0)
            requested = (
                seq * heads * qk * q_bytes
                + seq * topk * 4
                + seq * topk * (qk + dv) * kv_bytes
                + seq * heads * dv * 2
            )
            tile = int(_positive(model.get("key_tile")) or 64)
            workgroups = seq * math.ceil(topk / tile)
            warnings.append(
                "Sparse-MLA gathered bytes are requested traffic, not compulsory HBM traffic; "
                "measure cache/overlap before assigning a bandwidth roof."
            )
            return [
                {
                    "name": "sparse_mla_useful_work",
                    "flops": flops,
                    "requested_bytes": requested,
                    "workgroups": workgroups,
                    "diagnostic_only": True,
                }
            ], warnings
    return [], warnings


def _stage_result(stage: dict[str, Any], hardware: dict[str, Any]) -> dict[str, Any]:
    terms: dict[str, float] = {}
    flops = _positive(stage.get("flops"))
    hbm_bytes = _positive(stage.get("hbm_bytes") or stage.get("compulsory_hbm_bytes"))
    cache_bytes = _positive(
        stage.get("cache_bytes") or stage.get("l2_bytes") or stage.get("requested_l2_bytes")
    )
    latency = _positive(stage.get("latency_floor_us") or stage.get("serial_us"))
    if flops:
        terms["compute_us"] = flops / (hardware["compute_tflops"] * 1e12) * 1e6
    if hbm_bytes:
        terms["hbm_us"] = hbm_bytes / (hardware["hbm_tbs"] * 1e12) * 1e6
    if cache_bytes and hardware.get("cache_tbs"):
        terms["cache_us"] = cache_bytes / (hardware["cache_tbs"] * 1e12) * 1e6
    if latency:
        terms["latency_us"] = latency
    governing = max(terms, key=terms.get) if terms else None
    measured = _positive(stage.get("measured_us"))
    removable = bool(stage.get("removable_overhead"))
    bound = round(terms[governing], 6) if governing else (0.0 if removable else None)
    result = {
        "name": str(stage.get("name") or "stage"),
        "group": str(stage.get("overlap_group") or stage.get("name") or "stage"),
        "terms_us": {key: round(value, 6) for key, value in terms.items()},
        "bound_us": bound,
        "governing_term": governing,
        "diagnostic_only": bool(stage.get("diagnostic_only")),
    }
    if measured is not None:
        result["measured_us"] = round(measured, 6)
    if measured is not None and bound is not None:
        result["gap_us"] = round(max(0.0, measured - bound), 6)
    if removable:
        result["removable_overhead"] = True
    if stage.get("evidence"):
        result["evidence"] = str(stage["evidence"])
    critical_path_share = _positive(stage.get("critical_path_share"))
    if critical_path_share is not None:
        result["critical_path_share"] = critical_path_share
    if stage.get("measurement_context"):
        result["measurement_context"] = str(stage["measurement_context"])
    for key in (
        "flops",
        "hbm_bytes",
        "compulsory_hbm_bytes",
        "l2_bytes",
        "requested_l2_bytes",
        "cache_bytes",
        "requested_bytes",
        "workgroups",
    ):
        if key in stage:
            result[key] = stage[key]
    workgroups = _positive(stage.get("workgroups"))
    if workgroups:
        result["cu_coverage"] = round(min(1.0, workgroups / hardware["cu_count"]), 4)
    return result


def _compose(stages: list[dict[str, Any]]) -> float | None:
    groups: OrderedDict[str, list[float]] = OrderedDict()
    for stage in stages:
        raw_bound = stage.get("bound_us")
        if isinstance(raw_bound, (int, float)) and math.isfinite(raw_bound) and raw_bound >= 0:
            bound = float(raw_bound)
            groups.setdefault(str(stage["group"]), []).append(bound)
    if not groups:
        return None
    return sum(max(values) for values in groups.values())


def analyze_kernel_task(
    task: dict[str, Any],
    *,
    benchmark_output: str = "",
    gpu_target: str = "",
    pmc: dict[str, Any] | None = None,
    measured_us: float | None = None,
) -> dict[str, Any]:
    """Return a machine-readable, evidence-graded roofline ledger."""
    model = task.get("roofline_model")
    model = model if isinstance(model, dict) else {}
    hardware = _hardware(task, model, gpu_target)
    contract = _contract(task)
    stages = _explicit_stages(model)
    inferred = not stages
    warnings: list[str] = []
    if inferred:
        stages, inferred_warnings = _infer_stage(task, model)
        warnings.extend(inferred_warnings)
    stage_results = [_stage_result(stage, hardware) for stage in stages]
    model_floor = _compose(stage_results)
    pedestal = _positive(model.get("graph_pedestal_us")) or 0.0
    model_domain = str(model.get("timing_domain") or "unknown")
    needs_cache_ceiling = any(
        _positive(stage.get("cache_bytes") or stage.get("l2_bytes")) for stage in stages
    )
    # ``complete`` is an evidence claim, not permission to promote an inferred
    # diagnostic.  Require an explicit stage ledger and reject stages marked
    # diagnostic-only; otherwise a sparse requested-byte estimate could become
    # an engineering acceptance roof by accident.
    explicit_complete = (
        bool(model.get("complete"))
        and bool(_explicit_stages(model))
        and model_floor is not None
        and all(stage.get("bound_us") is not None for stage in stage_results)
        and not any(stage.get("diagnostic_only") for stage in stage_results)
    )
    model_complete = (
        explicit_complete
        and hardware["source"] != "mixed_with_maf_defaults"
        and (not needs_cache_ceiling or bool(hardware.get("cache_tbs")))
        and (model_domain != "graph" or pedestal > 0)
    )
    if model_complete:
        model_floor += pedestal

    benchmark = _benchmark_measurement(benchmark_output, task)
    host_measurement = _positive(measured_us)
    measured = host_measurement or contract["measured_us"] or (benchmark and benchmark["us"])
    engineering = contract["engineering_bound_us"] or (model_floor if model_complete else None)

    # An isolated stage graph can have a materially different cache and graph
    # scheduling context from the complete operator.  When a profiler supplies
    # critical-path shares, attribute the whole-operator measurement with those
    # shares instead of subtracting isolated medians and inventing a handoff
    # residual.  Shares are useful only when they form a complete partition.
    share_stages = [
        stage for stage in stage_results if _positive(stage.get("critical_path_share"))
    ]
    share_sum = sum(float(stage["critical_path_share"]) for stage in share_stages)
    shares_complete = bool(
        measured
        and share_stages
        and len(share_stages) == len(stage_results)
        and math.isclose(share_sum, 1.0, rel_tol=0.02, abs_tol=0.02)
    )
    if shares_complete:
        for stage in stage_results:
            if "measured_us" in stage:
                stage["isolated_measured_us"] = stage["measured_us"]
            attributed = float(measured) * float(stage["critical_path_share"]) / share_sum
            stage["measured_us"] = round(attributed, 6)
            stage["attribution_source"] = "critical_path_share"
            if stage.get("bound_us") is not None:
                stage["gap_us"] = round(
                    max(0.0, attributed - float(stage["bound_us"])), 6
                )
    else:
        for stage in stage_results:
            if not str(stage.get("measurement_context") or "").startswith("isolated"):
                continue
            if "gap_us" in stage:
                stage["isolated_gap_us"] = stage.pop("gap_us")
        if any("isolated_gap_us" in stage for stage in stage_results):
            warnings.append(
                "Isolated-stage timings are excluded from whole-operator gap attribution; "
                "supply a complete critical-path share partition."
            )
    contract_matches_model = bool(
        contract["engineering_bound_us"]
        and model_complete
        and model_floor is not None
        and math.isclose(contract["engineering_bound_us"], model_floor, rel_tol=0.01, abs_tol=0.02)
    )
    contract_evidenced = bool(contract["calibrated"] or contract_matches_model)
    contract_consistent = bool(
        not (contract["engineering_bound_us"] and model_complete) or contract_matches_model
    )
    evidence = (
        ("calibrated_contract" if contract_evidenced else "unverified_contract")
        if contract["engineering_bound_us"]
        else ("stage_ledger" if model_complete else "diagnostic_only")
    )
    if hardware["source"] == "mixed_with_maf_defaults":
        warnings.append(
            "Compute/HBM ceilings use generic MAF fractions; add workload-matched "
            "measured ceilings."
        )
    if model_domain == "graph" and not pedestal:
        warnings.append("Graph timing domain has no measured graph/dispatch pedestal.")
    if share_stages and not shares_complete:
        warnings.append(
            "Critical-path stage shares are incomplete or do not sum to one; "
            "they are diagnostic only and are not used for gap attribution."
        )
    for stage in stage_results:
        coverage = stage.get("cu_coverage")
        if coverage is not None and coverage < 1.0:
            warnings.append(
                f"{stage['name']} launches {stage['workgroups']} workgroups for "
                f"{hardware['cu_count']} CUs ({coverage * 100:.0f}% device coverage); "
                "this is underfill evidence, not wave occupancy."
            )

    efficiency = engineering / measured if engineering and measured else None
    target = contract["target_fraction"]
    timing_domain = contract["timing_domain"] if contract["engineering_bound_us"] else model_domain
    acceptance_ready = bool(
        engineering
        and measured
        and timing_domain != "unknown"
        and (not contract["engineering_bound_us"] or contract_evidenced)
        and contract_consistent
    )
    measured_stage_gap = sum(
        float(stage.get("gap_us") or 0.0) for stage in stage_results
    )
    total_gap = max(0.0, measured - engineering) if measured and engineering else None
    residual_gap = (
        max(0.0, total_gap - measured_stage_gap) if total_gap is not None else None
    )
    gap_distribution = [
        {
            "name": stage["name"],
            "gap_us": stage["gap_us"],
            "share": round(stage["gap_us"] / total_gap, 6) if total_gap else None,
            "evidence": stage.get("evidence"),
        }
        for stage in stage_results
        if _positive(stage.get("gap_us"))
    ]
    if residual_gap and residual_gap > 1e-6:
        gap_distribution.append(
            {
                "name": "unattributed_residual",
                "gap_us": round(residual_gap, 6),
                "share": round(residual_gap / total_gap, 6) if total_gap else None,
                "evidence": "whole measurement minus bounded stage gaps",
            }
        )
    result: dict[str, Any] = {
        "version": 1,
        "status": "ok" if acceptance_ready else "needs_evidence",
        "operation": task.get("operation") or task.get("task_id") or "unknown",
        "scope": _primary_shape(task),
        "timing_domain": timing_domain,
        "acceptance_ready": acceptance_ready,
        "evidence_level": evidence,
        "hardware": hardware,
        "measurement": {
            "us": measured,
            "source": (
                "host_wallclock"
                if host_measurement
                else (
                    contract["evidence"]
                    if contract["measured_us"]
                    else (benchmark or {}).get("source")
                )
            ),
        },
        "stages": stage_results,
        "diagnostic_floor_us": round(model_floor, 6) if model_floor is not None else None,
        "engineering_bound_us": round(engineering, 6) if engineering else None,
        "target_fraction": target,
        "efficiency": round(efficiency, 6) if efficiency else None,
        "gap_us": round(max(0.0, measured - engineering), 6) if measured and engineering else None,
        "target_latency_us": round(engineering / target, 6) if engineering else None,
        "gap_distribution": gap_distribution,
        "warnings": list(dict.fromkeys(warnings)),
    }
    if contract["engineering_bound_us"] and not contract_evidenced:
        result["warnings"].append(
            "Explicit engineering bound lacks a reproducible calibration equation/evidence "
            "or a matching complete stage ledger; use it for steering, not acceptance."
        )
    if contract["engineering_bound_us"] and model_complete and not contract_matches_model:
        result["warnings"].append(
            "Explicit engineering bound does not match the complete stage-ledger result."
        )
    if (
        benchmark
        and contract["measured_us"]
        and abs(benchmark["us"] - contract["measured_us"]) > 0.01
    ):
        result["observed_benchmark"] = benchmark
        result["warnings"].append(
            "Benchmark and contract timings differ; do not combine them until their "
            "timing domains match."
        )
    if pmc:
        kernels = pmc.get("analysis_kernels") or pmc.get("kernels") or []
        result["pmc"] = [
            {
                key: kernel.get(key)
                for key in (
                    "name",
                    "duration_ns",
                    "workgroups",
                    "grid_size",
                    "workgroup_size",
                    "diagnosis",
                )
            }
            for kernel in kernels[:4]
            if isinstance(kernel, dict)
        ]
    missing = []
    if not stages:
        missing.append("stage FLOP/traffic ledger")
    if not engineering:
        missing.append("scope-matched engineering bound or complete roofline_model")
    if not measured:
        missing.append("scope-matched measured latency")
    if timing_domain == "unknown":
        missing.append("explicit timing domain (raw_kernel, graph, or e2e)")
    if contract["engineering_bound_us"] and not contract_evidenced:
        missing.append("reproducible calibration equation/evidence or matching complete stage ledger")
    if not contract_consistent:
        missing.append("agreement between explicit bound and complete stage ledger")
    if needs_cache_ceiling and not hardware.get("cache_tbs"):
        missing.append("workload-matched effective cache ceiling")
    if (
        hardware["source"] == "mixed_with_maf_defaults"
        and not contract["engineering_bound_us"]
    ):
        missing.append("workload-matched effective hardware ceilings")
    result["missing_evidence"] = missing
    return result


def compact_summary(assessment: dict[str, Any]) -> str:
    """One-line host/agent summary without flattening evidence quality."""
    measured = _positive((assessment.get("measurement") or {}).get("us"))
    bound = _positive(assessment.get("engineering_bound_us"))
    efficiency = _positive(assessment.get("efficiency"))
    if measured and bound and efficiency:
        summary = (
            f"{assessment.get('timing_domain', 'unknown')} {measured:.3f} us / "
            f"{bound:.3f} us = {efficiency * 100:.1f}% of engineering roofline "
            f"({assessment.get('evidence_level')})"
        )
        if not assessment.get("acceptance_ready"):
            return summary + "; acceptance blocked by missing scope/domain evidence"
        return summary
    floor = _positive(assessment.get("diagnostic_floor_us"))
    missing = ", ".join(assessment.get("missing_evidence") or [])
    prefix = f"diagnostic floor {floor:.3f} us; " if floor else ""
    return prefix + "engineering roofline unresolved" + (f"; missing: {missing}" if missing else "")


def gap_directive(assessment: dict[str, Any]) -> str:
    """Compact, evidence-safe next-edit direction for an optimization agent."""
    summary = compact_summary(assessment)
    stages = assessment.get("stages") or []
    bounded = [stage for stage in stages if _positive(stage.get("bound_us"))]
    measured_gaps = [stage for stage in stages if _positive(stage.get("gap_us"))]
    largest = (
        max(measured_gaps, key=lambda stage: float(stage["gap_us"]))
        if measured_gaps
        else (max(bounded, key=lambda stage: float(stage["bound_us"])) if bounded else None)
    )
    underfilled = [
        stage
        for stage in stages
        if _positive(stage.get("cu_coverage")) is not None and float(stage["cu_coverage"]) < 1.0
    ]
    details: list[str] = []
    if largest:
        term = str(largest.get("governing_term") or "unknown").removesuffix("_us")
        if _positive(largest.get("gap_us")):
            details.append(
                f"largest measured gap={largest.get('name')} "
                f"({float(largest['gap_us']):.3f} us above its {term} floor)"
            )
        else:
            details.append(
                f"largest modeled stage={largest.get('name')} ({term}, "
                f"{float(largest['bound_us']):.3f} us)"
            )
    if underfilled:
        stage = min(underfilled, key=lambda item: float(item["cu_coverage"]))
        details.append(
            f"device coverage={float(stage['cu_coverage']) * 100:.0f}% from "
            f"{stage.get('workgroups')} workgroups (not wave occupancy)"
        )
    if assessment.get("engineering_bound_us"):
        details.append("edit must reduce a measured critical-path term")
    else:
        details.append("do not claim an engineering target until missing evidence is supplied")
    return summary + ("; " + "; ".join(details) if details else "")
