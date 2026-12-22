# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Regression tests for the bench gate.

The bench/PMC step must be gated on CORRECTNESS stages only. A correct-but-slower
candidate — i.e. a failed DECISION stage such as Stage 6 "Speed vs incumbent" — must
still reach bench -> PMC -> analyze (it is reverted later by the keep/revert decision on
the authoritative bench). Keying the gate on ``all_passed`` instead would let a decision
stage silently gate bench and false-reject genuine speedups.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from kernel_agents.loop.validation import ValidationReport, ValidationResult
from kernel_agents.mcp_server.tools import bench as bench_tool
from kernel_agents.mcp_server.tools import test as test_tool

_CORRECT = [(s, True, "correctness") for s in (1, 2, 3, 4, 5)]


def _report(stage_flags):
    """stage_flags: list of (stage:int, passed:bool, kind:str)."""
    return ValidationReport(results=[
        ValidationResult(stage=s, stage_name=f"stage{s}", passed=p, details="", kind=k)
        for (s, p, k) in stage_flags
    ])


def test_correct_but_slower_passes_correctness_gate():
    # stages 1-5 pass, Stage 6 (speed, decision) fails -> correctness gate PASSES so bench
    # runs; the report is NOT all-passed, so the candidate is reverted AFTER bench+PMC.
    r = _report(_CORRECT + [(6, False, "decision")])
    assert r.correctness_passed is True
    assert r.all_passed is False


def test_correctness_failure_blocks_bench():
    r = _report([(1, True, "correctness"), (2, True, "correctness"),
                 (3, False, "correctness"), (4, True, "correctness"), (5, True, "correctness")])
    assert r.correctness_passed is False


def test_decision_stage_never_gates_bench():
    # Flipping ONLY the decision stage must not change the bench gate. This is the exact
    # invariant the gate must preserve.
    passing6 = _report(_CORRECT + [(6, True, "decision")])
    failing6 = _report(_CORRECT + [(6, False, "decision")])
    assert passing6.correctness_passed is True
    assert failing6.correctness_passed is True


def test_added_decision_stage_cannot_break_gate():
    # A future decision stage that fails must not block bench either (accretion-proof).
    r = _report(_CORRECT + [(7, False, "decision")])
    assert r.correctness_passed is True


def test_all_correctness_pass_is_correctness_passed():
    r = _report(_CORRECT)
    assert r.correctness_passed is True and r.all_passed is True


def test_stage6_pipeline_marks_decision_kind():
    # The real pipeline must construct Stage 6 with kind="decision" (else the gate reverts).
    import inspect

    from kernel_agents.loop import validation
    src = inspect.getsource(validation)
    assert 'stage=6, stage_name="Speed vs incumbent"' in src
    # the Stage-6 append must carry kind="decision"
    idx = src.index('stage=6, stage_name="Speed vs incumbent"')
    assert 'kind="decision"' in src[idx:idx + 300]


def test_validation_pipeline_can_stop_after_shape_sweep(monkeypatch):
    from kernel_agents.loop import validation

    calls = []

    async def fake_correctness(**kwargs):
        calls.append(tuple(kwargs["driver_args"]))
        return {"passed": True, "snr_db": 40.0, "message": "ok"}

    async def fake_bench(**kwargs):
        raise AssertionError("speed stage should not run")

    monkeypatch.setattr(validation, "test_correctness", fake_correctness)
    monkeypatch.setattr(validation, "bench_wallclock", fake_bench)

    report = asyncio.run(validation.run_validation_pipeline(
        driver_script="driver.py",
        shapes={
            "minimal": {"seq": 1},
            "primary": {"seq": 24},
            "validation": [{"seq": 1}, {"seq": 6}, {"seq": 24}],
        },
        run_speed_stage=False,
        max_correctness_stage=2,
    ))

    assert [r.stage for r in report.results] == [1, 2]
    assert report.correctness_passed is True
    assert len(calls) == 4  # smoke + three cheap sweep shapes


def test_shape_sweep_failure_summary_includes_driver_diagnostic(monkeypatch):
    from kernel_agents.loop import validation

    async def fake_correctness(**kwargs):
        shape = ",".join(kwargs["driver_args"])
        if "seq=24" in shape:
            return {
                "passed": False,
                "message": "DRIVER CRASHED (exit 1)",
                "output": "  FAIL: RuntimeError: quality delta vs TileLang -0.0162 dB\nSNR: 39.50 dB",
            }
        return {"passed": True, "snr_db": 39.6, "message": "ok"}

    async def fake_bench(**kwargs):
        raise AssertionError("speed stage should not run")

    monkeypatch.setattr(validation, "test_correctness", fake_correctness)
    monkeypatch.setattr(validation, "bench_wallclock", fake_bench)

    report = asyncio.run(validation.run_validation_pipeline(
        driver_script="driver.py",
        shapes={
            "minimal": {"seq": 1},
            "primary": {"seq": 24},
            "validation": [{"seq": 1}, {"seq": 6}, {"seq": 24}],
        },
        run_speed_stage=False,
        max_correctness_stage=2,
    ))

    assert report.correctness_passed is False
    summary = report.summary()
    assert "seq=24" in summary
    assert "quality delta vs TileLang -0.0162 dB" in summary


def test_a_failed_validation_reports_the_drivers_findings_before_a_noisy_stderr(tmp_path: Path):
    from kernel_agents.loop import validation
    driver = tmp_path / "driver.py"
    driver.write_text(
        "import sys\n"
        'print("aklr_findings: n_tokens=6 too_many_launches")\n'
        'print("allclose: False")\n'
        'print("queue-intercept warning " * 200, file=sys.stderr)\n'
    )
    report = asyncio.run(validation.run_validation_pipeline(
        str(driver), shapes={"primary": {}, "minimal": {}}, timeout_per_stage=30, run_speed_stage=False
    ))
    summary = report.summary()
    assert "Smoke test: FAIL" in summary and "aklr_findings: n_tokens=6 too_many_launches" in summary


def test_a_failure_output_keeps_the_stdout_findings_before_a_noisy_stderr(tmp_path: Path):
    driver = tmp_path / "driver.py"
    driver.write_text(
        "import sys\n"
        'print("aklr_findings: n_tokens=6 too many launches")\n'
        'print("allclose: False")\n'
        'print("queue-intercept warning " * 200, file=sys.stderr)\n'
    )
    result = asyncio.run(test_tool.test_correctness(str(driver), timeout_sec=30))
    assert "aklr_findings: n_tokens=6 too many launches" in result["output"]
    assert "allclose: False" in result["output"]


def test_a_bench_failure_output_keeps_the_stdout_before_a_noisy_stderr(tmp_path: Path):
    driver = tmp_path / "driver.py"
    driver.write_text(
        "import sys\n"
        'print("median_ms: not-a-number")\n'
        'print("queue-intercept warning " * 200, file=sys.stderr)\n'
    )
    result = asyncio.run(bench_tool.bench_wallclock(str(driver), warmup_iters=1, bench_iters=1, timeout_sec=30))
    assert result["success"] is False and "median_ms: not-a-number" in result["output"]


def test_driver_output_tail_keeps_stderr_when_stdout_fills_the_limit():
    stdout = "stdout line\n" * 200 + "aklr_findings: m=8 numeric_mismatch"
    stderr = "warning " * 200 + "\nTraceback: RuntimeError: boom"
    output = test_tool.driver_output_tail(stdout, stderr)
    assert len(output) <= 1500
    assert "aklr_findings: m=8 numeric_mismatch" in output
    assert "Traceback: RuntimeError: boom" in output
