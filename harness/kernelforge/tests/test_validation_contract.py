# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The validation pipeline judges real driver subprocesses by their KF_RESULT."""

from __future__ import annotations

import asyncio
import textwrap

from kernel_agents.loop.validation import run_validation_pipeline
from kernel_agents.pipeline.driver_contract import CorrectnessSpec

SHAPES = {
    "minimal": {"rows": 1},
    "primary": {"rows": 6},
    "validation": [{"rows": 1}, {"rows": 48}],
}

DRIVER = textwrap.dedent('''
    import argparse, os, random
    from kernel_agents.driver_api import emit_result

    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", default="")
    parser.add_argument("--mode", default="")
    args, _ = parser.parse_known_args()
    behavior = os.environ.get("KF_TEST_BEHAVIOR", "good")
    shape = "rows=6" if behavior == "ignore_shape" else args.shape
    logits_snr = 12.0 if behavior == "broken_logits" else 61.0
    digest = "logits-v1"
    if behavior == "nondeterministic":
        digest = f"logits-{random.random()}"
    if behavior == "changed_numerics":
        digest = "logits-v2"
    # The legacy single SNR line only reflects the GEMV, like the GLM-5.2 driver.
    print("SNR: 55.624550 dB")
    emit_result(
        shape=shape,
        mode=args.mode,
        checks={"gemv": {"snr_db": 55.62455}, "logits": {"snr_db": logits_snr}},
        digests={"logits": digest},
        print_fn=lambda line: print(line) if line.startswith("KF_RESULT") else None,
    )
''')


def _run(tmp_path, monkeypatch, behavior, **kwargs):
    driver = tmp_path / "driver.py"
    driver.write_text(DRIVER)
    monkeypatch.setenv("KF_TEST_BEHAVIOR", behavior)
    spec = CorrectnessSpec.from_task(
        {"correctness": {"checks": {"gemv": {"min_snr_db": 35}, "logits": {"min_snr_db": 40}}}}
    )
    return asyncio.run(
        run_validation_pipeline(
            driver_script=str(driver),
            shapes=SHAPES,
            snr_threshold=35.0,
            timeout_per_stage=60,
            run_speed_stage=False,
            correctness=kwargs.pop("correctness", spec),
            **kwargs,
        )
    )


def test_all_stages_pass_and_record_digests(tmp_path, monkeypatch):
    report = _run(tmp_path, monkeypatch, "good")
    assert report.correctness_passed, report.summary()
    assert report.digests == {"logits": "logits-v1"}
    assert report.passed_checks == {"gemv", "logits"}
    assert "bitwise identical" in report.results[3].details


def test_a_broken_downstream_kernel_fails_despite_a_passing_snr_line(tmp_path, monkeypatch):
    report = _run(tmp_path, monkeypatch, "broken_logits")
    assert not report.correctness_passed
    assert report.failed_stage == 1
    assert "check logits SNR 12.00 dB < 40 dB" in report.results[0].details


def test_ignored_shape_fails_the_shape_sweep(tmp_path, monkeypatch):
    report = _run(tmp_path, monkeypatch, "ignore_shape")
    assert report.failed_stage == 1  # smoke asks for rows=1, driver ran rows=6
    assert "--shape ignored" in report.results[0].details


def test_nondeterministic_outputs_fail_bitwise_determinism(tmp_path, monkeypatch):
    report = _run(tmp_path, monkeypatch, "nondeterministic")
    assert report.failed_stage == 4
    assert "differ bitwise" in report.results[3].details


def test_bitexact_regression_against_baseline_digests(tmp_path, monkeypatch):
    spec = CorrectnessSpec.from_task(
        {"correctness": {"checks": ["gemv", "logits"], "regression": "bitexact"}}
    )
    report = _run(
        tmp_path,
        monkeypatch,
        "changed_numerics",
        correctness=spec,
        baseline_digests={"logits": "logits-v1"},
    )
    assert report.failed_stage == 5
    assert "bit-exact regression" in report.results[4].details


def test_bitexact_requires_real_baseline_and_candidate_digests(tmp_path, monkeypatch):
    spec = CorrectnessSpec.from_task(
        {"correctness": {"checks": ["gemv", "logits"], "regression": "bitexact"}}
    )
    missing_baseline = _run(
        tmp_path,
        monkeypatch,
        "good",
        correctness=spec,
        baseline_digests={},
    )
    assert missing_baseline.failed_stage == 5
    assert "non-empty baseline" in missing_baseline.results[4].details

    captured = _run(
        tmp_path,
        monkeypatch,
        "good",
        correctness=spec,
        baseline_capture=True,
    )
    assert captured.correctness_passed
    assert captured.digests == {"logits": "logits-v1"}


ALLCLOSE_ONLY = textwrap.dedent('''
    print("allclose: True")
''')

ECHO_ONLY = textwrap.dedent('''
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", default="")
    parser.add_argument("--mode", default="")
    args, _ = parser.parse_known_args()
    print("SNR: 5.0 dB")
    print('KF_RESULT {"shape": "%s", "mode": "%s", "checks": {}}' % (args.shape, args.mode))
''')


def test_allclose_only_driver_still_passes_determinism(tmp_path):
    driver = tmp_path / "driver.py"
    driver.write_text(ALLCLOSE_ONLY)
    report = asyncio.run(run_validation_pipeline(
        driver_script=str(driver), shapes=SHAPES, snr_threshold=35.0,
        timeout_per_stage=60, run_speed_stage=False,
    ))
    assert report.correctness_passed, report.summary()
    assert "unverifiable" in report.results[3].details


def test_payload_without_checks_cannot_turn_a_failure_into_a_pass(tmp_path):
    driver = tmp_path / "driver.py"
    driver.write_text(ECHO_ONLY)
    report = asyncio.run(run_validation_pipeline(
        driver_script=str(driver), shapes=SHAPES, snr_threshold=35.0,
        timeout_per_stage=60, run_speed_stage=False,
    ))
    assert report.failed_stage == 1
    assert "SNR=5.00 dB" in report.results[0].details
