# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""6-stage validation pipeline — inspired by AutoKernel.

Every kernel modification must pass ALL stages before it is banked. Stages 1-5
prove the kernel is NUMERICALLY correct; a fast-but-wrong kernel is rejected.
Stage 6 proves it is actually FASTER than the kernel it replaces — a correct-but-
slower kernel is ALSO rejected. Passing stage 6 makes the win PROVISIONAL: it must
still be confirmed by an e2e A/B (device-time savings only convert to TPOT when the
kernel is serial on the critical path).

Stages:
  1. Smoke test — basic functionality on minimal shape
  2. Shape sweep — correctness across multiple input dimensions
  3. Numerical stability — edge cases (overflow, underflow, denormals)
  4. Determinism — bitwise reproducibility across runs (output digests); drivers
     without digests fall back to an SNR-stability proxy
  5. Full correctness — SNR gate on target shape (plus bit-exact regression
     against the baseline's digests when the task asks for it)
  6. Speed vs incumbent — device time vs the REPLACED kernel at the production shape

Why stage 6 exists: the DSv4 ``a16w8`` experiment passed all 5 correctness stages
(cos=1.0) but ran ~2.5x slower than the tuned incumbent ``a8w8`` GEMM and
regressed e2e by +2ms/step. Correctness is necessary, not sufficient — a win must
be measured in TIME against the actual incumbent, not just SNR.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kernel_agents.mcp_server.tools.bench import bench_wallclock
from kernel_agents.mcp_server.tools.test import test_correctness
from kernel_agents.pipeline.driver_contract import (
    CorrectnessSpec,
    determinism_verdict,
    digest_mismatches,
    evaluate_kf_result,
)
from kernel_agents.pipeline.perf_gate import e2e_confirmation_note, evaluate_speed


@dataclass
class ValidationResult:
    """Result of the 5-stage validation pipeline."""

    stage: int
    stage_name: str
    passed: bool
    details: str
    snr_db: float | None = None
    # "correctness" stages GATE the benchmark (a failure => skip bench). "decision" stages
    # (e.g. Stage 6 "Speed vs incumbent") must NOT gate bench/PMC — the keep/revert decision
    # is made later on the authoritative bench. See ValidationReport.correctness_passed.
    kind: str = "correctness"

    def __str__(self):
        status = "PASS" if self.passed else "FAIL"
        snr = f" (SNR={self.snr_db:.1f} dB)" if self.snr_db is not None else ""
        return f"  Stage {self.stage} [{self.stage_name}]: {status}{snr} — {self.details}"


@dataclass
class ValidationReport:
    """Full report from the 5-stage pipeline."""

    results: list[ValidationResult] = field(default_factory=list)
    # Output digests from the primary-shape full-correctness run (stage 5), when
    # the driver reports them. The loop records the baseline's for bit-exact
    # regression and cleanup checks.
    digests: dict[str, str] = field(default_factory=dict)
    # Structured checks that passed at stage 5 (coverage accounting).
    passed_checks: set[str] = field(default_factory=set)

    @property
    def all_passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def correctness_passed(self) -> bool:
        """True iff every CORRECTNESS stage passed. This — NOT ``all_passed`` — is what
        gates the benchmark: a correct-but-slower candidate (a failed ``decision`` stage
        such as Stage 6 "Speed vs incumbent") must still reach bench -> PMC -> analyze; it
        is reverted later by the keep/revert decision on the authoritative bench. Keying the
        bench gate on ``all_passed`` is the stage-6 regression (adding a decision stage
        silently changed the gate and false-rejected genuine wins)."""
        return all(r.passed for r in self.results if r.kind == "correctness")

    @property
    def failed_stage(self) -> int | None:
        for r in self.results:
            if not r.passed:
                return r.stage
        return None

    def summary(self) -> str:
        lines = ["Validation Pipeline:"]
        for r in self.results:
            status = "PASS" if r.passed else "FAIL"
            snr = f" SNR={r.snr_db:.1f}dB" if r.snr_db is not None else ""
            detail = _short_detail(r.details) if not r.passed else ""
            suffix = f" — {detail}" if detail else ""
            lines.append(f"  {r.stage}. {r.stage_name}: {status}{snr}{suffix}")
        verdict = "ALL PASSED" if self.all_passed else f"FAILED at stage {self.failed_stage}"
        lines.append(f"  Verdict: {verdict}")
        return "\n".join(lines)


async def run_validation_pipeline(
    driver_script: str,
    shapes: dict,
    snr_threshold: float = 30.0,
    timeout_per_stage: int = 60,
    incumbent_bench_args: list[str] | None = None,
    min_speedup: float = 1.05,
    run_speed_stage: bool = True,
    max_correctness_stage: int = 5,
    correctness: CorrectnessSpec | None = None,
    baseline_digests: dict[str, str] | None = None,
    baseline_capture: bool = False,
) -> ValidationReport:
    """Run the 6-stage validation pipeline.

    Args:
        driver_script: Test driver that accepts --shape and --mode flags, and a
            ``--bench-mode`` that times the CANDIDATE kernel (prints ``median_ms:``).
        shapes: Dict with 'minimal', 'primary', and optional 'edge' shapes.
        snr_threshold: SNR gate threshold.
        timeout_per_stage: Max seconds per validation stage.
        incumbent_bench_args: Driver args that time the INCUMBENT kernel (the one
            being replaced) at the SAME production shape. REQUIRED for stage 6 —
            without it stage 6 hard-fails (a win cannot be proven with no baseline).
            e.g. ``["--shape", "<primary>", "--bench-mode", "incumbent"]``.
        min_speedup: required device-time margin over the incumbent (default 1.05).
        run_speed_stage: Whether to run stage 6. Cheap-oracle gates set this to
            False so correctness can be checked without paying an extra bench.
        max_correctness_stage: Highest correctness stage to run (1..5).
            Cheap-oracle gates usually run through stage 2, then full
            validation is reserved for candidates that clear the speed gate.
        correctness: The task's structured correctness policy. Every run is
            judged per check (``KF_RESULT``), shape/mode echoes must match, and
            determinism is bitwise when digests are available.
        baseline_digests: Pristine-baseline digests for ``regression: bitexact``.
        baseline_capture: Capture the pristine baseline for a bit-exact task.
            Digests are required, but are not compared against another run.

    Returns:
        ValidationReport with results from all completed stages.
    """
    report = ValidationReport()
    spec = correctness or CorrectnessSpec()
    minimal = shapes.get("minimal", shapes.get("validation", [{}])[0] if shapes.get("validation") else {})
    primary = shapes.get("primary", {})

    async def run_checked(shape: dict, mode: str | None, threshold: float, timeout: int) -> dict:
        shape_text = _shape_str(shape)
        args = ["--shape", shape_text] + (["--mode", mode] if mode else [])
        result = await test_correctness(
            driver_script=driver_script,
            driver_args=args,
            snr_threshold=threshold,
            timeout_sec=timeout,
        )
        return _apply_contract(result, spec, shape_text, mode, threshold)

    # Stage 1: Smoke test — basic functionality on minimal shape
    result = await run_checked(
        minimal, "smoke", snr_threshold - 10, timeout_per_stage  # relaxed for smoke
    )
    report.results.append(ValidationResult(
        stage=1, stage_name="Smoke test",
        passed=result["passed"],
        snr_db=result.get("snr_db"),
        details=result["message"] if result["passed"] else _failed_detail(result),
    ))
    if not result["passed"]:
        return report  # fail fast
    if max_correctness_stage <= 1:
        return report

    # Stage 2: Shape sweep — multiple dimensions
    sweep_shapes = shapes.get("validation", [minimal])
    all_pass = True
    min_snr = float("inf")
    failures: list[str] = []
    for shape in sweep_shapes:
        shape_text = _shape_str(shape)
        r = await run_checked(shape, None, snr_threshold, timeout_per_stage)
        if not r["passed"]:
            all_pass = False
            failures.append(_format_shape_failure(shape_text, r))
        if r.get("snr_db") is not None:
            min_snr = min(min_snr, r["snr_db"])

    detail = (
        f"{len(sweep_shapes)} shapes tested, min SNR={min_snr:.1f} dB"
        if min_snr != float("inf")
        else "no SNR data"
    )
    if failures:
        detail += "; failures: " + "; ".join(failures[:4])
    report.results.append(ValidationResult(
        stage=2, stage_name="Shape sweep",
        passed=all_pass,
        snr_db=min_snr if min_snr != float("inf") else None,
        details=detail,
    ))
    if not all_pass:
        return report
    if max_correctness_stage <= 2:
        return report

    # Stage 3: Numerical stability — edge cases
    stability_result = await run_checked(
        primary, "stability", snr_threshold - 5, timeout_per_stage  # relaxed for edge cases
    )
    report.results.append(ValidationResult(
        stage=3, stage_name="Numerical stability",
        passed=stability_result["passed"],
        snr_db=stability_result.get("snr_db"),
        details=stability_result["message"] if stability_result["passed"] else _failed_detail(stability_result),
    ))
    if not stability_result["passed"]:
        return report
    if max_correctness_stage <= 3:
        return report

    # Stage 4: Determinism — run twice on identical inputs, compare outputs.
    det_results = []
    for _ in range(2):
        r = await run_checked(primary, "determinism", snr_threshold, timeout_per_stage)
        det_results.append(r)

    det_pass = all(r["passed"] for r in det_results)
    if det_pass:
        det_pass, det_detail = determinism_verdict(spec, det_results[0], det_results[1])
    else:
        det_detail = "; ".join(_failed_detail(r) for r in det_results if not r["passed"])

    report.results.append(ValidationResult(
        stage=4, stage_name="Determinism",
        passed=det_pass,
        snr_db=det_results[0].get("snr_db") if det_results else None,
        details=det_detail,
    ))
    if not det_pass:
        return report
    if max_correctness_stage <= 4:
        return report

    # Stage 5: Full correctness — SNR gate on primary shape
    full_result = await run_checked(
        primary, None, snr_threshold, timeout_per_stage * 2  # more time for full shape
    )
    report.digests = dict(full_result.get("digests") or {})
    report.passed_checks = set(full_result.get("passed_checks") or ())
    if full_result["passed"] and spec.regression == "bitexact":
        if baseline_capture and not report.digests:
            full_result["passed"] = False
            full_result["message"] = (
                "FAIL: bit-exact baseline capture requires output digests"
            )
        elif baseline_capture:
            pass
        elif not baseline_digests:
            full_result["passed"] = False
            full_result["message"] = (
                "FAIL: bit-exact regression requires non-empty baseline output digests"
            )
        elif not report.digests:
            full_result["passed"] = False
            full_result["message"] = (
                "FAIL: bit-exact regression requires candidate output digests"
            )
        else:
            mismatched = digest_mismatches(baseline_digests, report.digests)
            if mismatched:
                full_result["passed"] = False
                full_result["message"] = (
                    "FAIL: bit-exact regression — outputs differ from the baseline: "
                    + ", ".join(mismatched[:6])
                )
    report.results.append(ValidationResult(
        stage=5, stage_name="Full correctness",
        passed=full_result["passed"],
        snr_db=full_result.get("snr_db"),
        details=full_result["message"] if full_result["passed"] else _failed_detail(full_result),
    ))
    if not full_result["passed"]:
        return report
    if not run_speed_stage:
        return report

    # Stage 6: Speed vs incumbent — the kernel must be FASTER than the one it
    # replaces, measured in device time at the production shape. Correctness (1-5)
    # is necessary but not sufficient: a correct-but-slower kernel regresses e2e.
    primary_shape = _shape_str(primary)
    cand = await bench_wallclock(
        driver_script=driver_script,
        driver_args=["--shape", primary_shape, "--bench-mode", "candidate"],
        timeout_sec=timeout_per_stage * 2,
    )
    incumbent_us = None
    if incumbent_bench_args is not None:
        inc = await bench_wallclock(
            driver_script=driver_script,
            driver_args=incumbent_bench_args,
            timeout_sec=timeout_per_stage * 2,
        )
        if inc.get("success") and inc.get("median_ms") is not None:
            incumbent_us = inc["median_ms"] * 1000.0
    candidate_us = (
        cand["median_ms"] * 1000.0
        if cand.get("success") and cand.get("median_ms") is not None
        else None
    )

    comp = evaluate_speed(
        candidate_us, incumbent_us, min_speedup=min_speedup, shape=primary_shape
    )
    details = comp.details
    if comp.passed:
        details += " | " + e2e_confirmation_note(comp)
    report.results.append(ValidationResult(
        stage=6, stage_name="Speed vs incumbent",
        passed=comp.passed,
        details=details,
        kind="decision",  # speed is a DECISION gate, not a correctness gate: must not block bench/PMC
    ))

    return report


def _apply_contract(
    result: dict,
    spec: CorrectnessSpec,
    shape_text: str,
    mode: str | None,
    snr_threshold: float,
) -> dict:
    """Judge a driver run by its structured checks when it reports them.

    A crashed/timed-out run keeps its failure. Otherwise a ``KF_RESULT`` payload
    (or a spec that requires one) makes the per-check verdict authoritative over
    the legacy single ``SNR:`` line, and the recorded SNR becomes the minimum
    over the reported checks.
    """
    payload = result.get("kf_result")
    if "DRIVER CRASHED" in str(result.get("message", "")) or "TIMEOUT" in str(
        result.get("message", "")
    ):
        return result
    if payload is None and not spec.require_structured:
        return result
    verdict = evaluate_kf_result(
        payload,
        spec,
        expected_shape=shape_text,
        expected_mode=mode,
        default_min_snr=snr_threshold,
    )
    result["passed_checks"] = verdict.passed_checks
    if verdict.min_snr_db is not None:
        result["snr_db"] = verdict.min_snr_db
    if verdict.passed and not verdict.evaluated:
        # A payload with no checks carries no verdict of its own; keep the
        # legacy SNR/allclose decision instead of turning it into a PASS.
        return result
    if verdict.passed:
        result["passed"] = True
        result["message"] = (
            f"PASS: {len(verdict.passed_checks)} checks"
            + (f", min SNR={verdict.min_snr_db:.2f} dB" if verdict.min_snr_db is not None else "")
        )
        result.pop("output", None)
    else:
        result["passed"] = False
        result["message"] = "FAIL: " + "; ".join(verdict.failures[:6])
    return result


def _shape_str(shape: dict) -> str:
    """Convert shape dict to CLI string."""
    if not shape:
        return "default"
    return ",".join(f"{k}={v}" for k, v in shape.items())


def _short_detail(text: str, limit: int = 700) -> str:
    """Compact a validation detail for next-iteration prompt feedback."""
    one_line = " ".join((text or "").split())
    if len(one_line) <= limit:
        return one_line
    return one_line[: limit - 1] + "…"


def _compact_driver_output(output: str, limit: int = 500) -> str:
    """Keep the actionable tail of a driver failure without feeding logs wholesale."""
    lines = [line.strip() for line in (output or "").splitlines() if line.strip()]
    signal = [
        line
        for line in lines
        if (
            line.startswith(("FAIL:", "VERDICT:", "ERROR:", "RuntimeError:", "aklr_findings:", "allclose:"))
            or "quality delta" in line
            or "speedup" in line
            or "SNR" in line
        )
    ]
    picked = signal or lines[-6:]
    return _short_detail(" | ".join(picked), limit)


def _failed_detail(result: dict, limit: int = 700) -> str:
    """A failed stage's detail: the driver's message, then the actionable end of its output (its findings)."""
    message = str(result.get("message", "failed"))
    output = _compact_driver_output(str(result.get("output", "")), limit)
    return f"{message}; {output}" if output else message


def _format_shape_failure(shape_text: str, result: dict) -> str:
    message = _short_detail(str(result.get("message", "failed")), 220)
    output = _compact_driver_output(str(result.get("output", "")), 420)
    if output:
        return f"{shape_text}: {message}; {output}"
    return f"{shape_text}: {message}"
