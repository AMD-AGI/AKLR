# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Structured per-check correctness, coverage, determinism and contract probes."""

from __future__ import annotations

import json

import pytest

from kernel_agents.driver_api import emit_result
from kernel_agents.pipeline.driver_contract import (
    CorrectnessSpec,
    canonical_shape,
    constant_snr_warning,
    covering_checks,
    determinism_verdict,
    digest_mismatches,
    evaluate_kf_result,
    parse_kf_result,
    probe_flag_honored,
    uncovered_files,
)

TASK = {
    "correctness": {
        "checks": {
            "gemv_q": {"min_snr_db": 35},
            "qk_cache": {"bitexact": True},
            "logits": {"min_snr_db": 40},
            "topk": {},
        },
        "coverage": {
            "csrc/dual_gemv_bf16.cuh": ["gemv_q"],
            "./csrc/qk_rope_hadamard_quant.cuh": ["qk_cache"],
            "csrc/paged_mqa_logits.cuh": ["logits", "topk"],
        },
    }
}


def _payload(**overrides):
    payload = {
        "shape": "rows=6,ctx=32768",
        "mode": "",
        "checks": {
            "gemv_q": {"snr_db": 55.6},
            "qk_cache": {"bitexact": True},
            "logits": {"snr_db": 61.0},
            "topk": {"passed": True},
        },
        "digests": {"logits": "aa", "topk": "bb"},
    }
    payload.update(overrides)
    return payload


def test_parse_kf_result_takes_last_well_formed_line():
    output = (
        "SNR: 50 dB\n"
        'KF_RESULT {"shape": "a=1", "checks": {}}\n'
        "KF_RESULT {not json}\n"
        'KF_RESULT {"shape": "a=2", "checks": {"x": true}}\n'
        "trailing log\n"
    )
    assert parse_kf_result(output)["shape"] == "a=2"
    assert parse_kf_result("SNR: 50 dB") is None


def test_canonical_shape_ignores_order_and_accepts_dicts():
    assert canonical_shape("b=2,a=1") == canonical_shape({"a": 1, "b": 2})
    assert canonical_shape("") == canonical_shape("default") == "default"


def test_spec_from_task_normalizes_paths_and_rejects_unknown_checks():
    spec = CorrectnessSpec.from_task(TASK)
    assert spec.require_structured
    assert covering_checks(spec, "csrc/qk_rope_hadamard_quant.cuh") == ["qk_cache"]
    assert spec.checks["qk_cache"].bitexact
    with pytest.raises(ValueError, match="undeclared"):
        CorrectnessSpec.from_task(
            {"correctness": {"checks": {"a": {}}, "coverage": {"k.cu": ["b"]}}}
        )
    with pytest.raises(ValueError, match="determinism"):
        CorrectnessSpec.from_task({"correctness": {"determinism": "sometimes"}})
    assert not CorrectnessSpec.from_task({}).active


def test_every_declared_check_must_be_reported_and_pass():
    spec = CorrectnessSpec.from_task(TASK)
    ok = evaluate_kf_result(_payload(), spec, expected_shape="ctx=32768,rows=6")
    assert ok.passed and ok.min_snr_db == 55.6
    assert ok.passed_checks == {"gemv_q", "qk_cache", "logits", "topk"}

    missing = _payload(checks={"gemv_q": {"snr_db": 55.6}})
    verdict = evaluate_kf_result(missing, spec)
    assert not verdict.passed
    assert "check logits not reported by the driver" in verdict.failures

    low = _payload()
    low["checks"]["logits"] = {"snr_db": 30.0}
    assert "check logits SNR 30.00 dB < 40 dB" in evaluate_kf_result(low, spec).failures

    inexact = _payload()
    inexact["checks"]["qk_cache"] = {"snr_db": 80.0}
    assert any("requires bitexact" in f for f in evaluate_kf_result(inexact, spec).failures)


def test_driver_reported_failure_is_binding_even_when_task_does_not_list_it():
    spec = CorrectnessSpec()
    verdict = evaluate_kf_result(
        {"checks": {"hist_zero": False, "logits": 52.0}}, spec, default_min_snr=35.0
    )
    assert not verdict.passed
    assert verdict.failures == ["check hist_zero failed"]
    # An explicit verdict makes an attached SNR informational.
    info = evaluate_kf_result(
        {"checks": {"topk": {"passed": True, "snr_db": 3.0}}}, spec, default_min_snr=35.0
    )
    assert info.passed


def test_shape_and_mode_echo_mismatch_fails():
    spec = CorrectnessSpec.from_task(TASK)
    verdict = evaluate_kf_result(
        _payload(shape="rows=6,ctx=32768", mode=""),
        spec,
        expected_shape="rows=48,ctx=32768",
        expected_mode="stability",
    )
    assert not verdict.passed
    assert any("--shape ignored" in f for f in verdict.failures)
    assert any("--mode ignored" in f for f in verdict.failures)


def test_missing_kf_result_fails_only_when_the_task_requires_it():
    assert evaluate_kf_result(None, CorrectnessSpec()).passed
    verdict = evaluate_kf_result(None, CorrectnessSpec.from_task(TASK))
    assert not verdict.passed and "KF_RESULT" in verdict.failures[0]


def test_determinism_is_bitwise_with_digests_and_a_labelled_proxy_without():
    spec = CorrectnessSpec()
    same = {"digests": {"logits": "aa"}, "snr_db": 50.0}
    other = {"digests": {"logits": "ab"}, "snr_db": 50.0}
    assert determinism_verdict(spec, same, dict(same)) == (
        True, "bitwise identical across runs (1 digests)"
    )
    passed, detail = determinism_verdict(spec, same, other)
    assert not passed and "logits" in detail

    # Legacy allclose-only drivers retain the old permissive 60 dB proxy.
    passed, detail = determinism_verdict(spec, {"snr_db": 50.0}, {"snr_db": 46.0})
    assert passed and "not bitwise" in detail
    # Opting into a correctness block uses the safer 3 dB default.
    structured = CorrectnessSpec.from_task(
        {"correctness": {"determinism": "tolerant"}}
    )
    assert not determinism_verdict(
        structured, {"snr_db": 50.0}, {"snr_db": 46.0}
    )[0]
    tolerant = CorrectnessSpec.from_task(
        {"correctness": {"determinism": "tolerant", "determinism_tolerance_db": 60}}
    )
    assert determinism_verdict(tolerant, {"snr_db": 50.0}, {"snr_db": 46.0})[0]
    bitwise = CorrectnessSpec.from_task({"correctness": {"determinism": "bitwise"}})
    assert not determinism_verdict(bitwise, {"snr_db": 50.0}, {"snr_db": 50.0})[0]


def test_coverage_helpers():
    spec = CorrectnessSpec.from_task(TASK)
    assert uncovered_files(spec, ["csrc/paged_mqa_logits.cuh", "csrc/topk_transform.cuh"]) == [
        "csrc/topk_transform.cuh"
    ]
    assert uncovered_files(CorrectnessSpec(), ["anything.cu"]) == []
    assert digest_mismatches({"a": "1", "b": "2"}, {"a": "1", "c": "3"}) == ["b", "c"]


def test_probe_detects_a_driver_that_ignores_shape():
    # The GLM-5.2 DSA driver: --shape accepted but unused; SNR printed to 6 decimals.
    base = {"signal": "SNR: 55.624550 dB\nallclose: True"}
    other = {"signal": "SNR: 55.624550 dB\nallclose: True"}
    finding = probe_flag_honored(
        "shape", "rows=48", other, base, reference_asked="--shape rows=6"
    )
    assert finding is not None and finding.level == "error"
    assert finding.code == "shape_ignored"

    low_precision = {"signal": "allclose: True"}
    finding = probe_flag_honored(
        "shape", "rows=48", low_precision, dict(low_precision), reference_asked="rows=6"
    )
    assert finding.level == "warn"

    honored = {"signal": "SNR: 55.101010 dB\nallclose: True"}
    assert probe_flag_honored("shape", "rows=48", honored, base, reference_asked="x") is None


def test_probe_uses_the_structured_echo_when_present():
    echoed = {"kf_result": {"mode": "", "checks": {}}}
    finding = probe_flag_honored("mode", "stability", echoed, {}, reference_asked="default")
    assert finding.code == "mode_ignored"
    ok = {"kf_result": {"mode": "stability"}}
    assert probe_flag_honored("mode", "stability", ok, {}, reference_asked="default") is None
    silent = {"kf_result": {"checks": {}}}
    assert probe_flag_honored("mode", "x", silent, {}, reference_asked="d").level == "warn"


def test_constant_snr_warning_flags_a_signal_that_never_moves():
    assert constant_snr_warning([55.62455] * 5)
    assert not constant_snr_warning([55.62455] * 4)
    assert not constant_snr_warning([55.62455] * 4 + [55.1])


def test_emit_result_prints_legacy_lines_and_a_parseable_payload():
    lines: list[str] = []
    payload = emit_result(
        shape="rows=6",
        mode="smoke",
        checks={"logits": {"snr_db": float("inf")}, "topk": {"passed": True}},
        digests={"topk": "precomputed"},
        print_fn=lines.append,
    )
    assert lines[0] == "SNR: 999.000000 dB"
    assert lines[1] == "allclose: True"
    parsed = parse_kf_result("\n".join(lines))
    assert parsed == json.loads(json.dumps(payload))
    assert parsed["digests"] == {"topk": "precomputed"}
    verdict = evaluate_kf_result(parsed, CorrectnessSpec(), expected_shape="rows=6",
                                 expected_mode="smoke")
    assert verdict.passed


def test_review_regressions_in_the_contract():
    import yaml

    # YAML 1.1 reads an unquoted `off` as False.
    task = yaml.safe_load("correctness:\n  determinism: off\n")
    assert CorrectnessSpec.from_task(task).determinism == "off"
    # A coverage entry must name a check.
    with pytest.raises(ValueError, match="at least one check"):
        CorrectnessSpec.from_task({"correctness": {"coverage": {"k.cu": []}}})
    # A shape echoed as a mapping is compared as a shape, not as its repr.
    verdict = evaluate_kf_result(
        {"shape": {"rows": 6}, "checks": {"x": True}}, CorrectnessSpec(), expected_shape="rows=6"
    )
    assert verdict.passed
    # A payload with no checks carries no verdict.
    assert evaluate_kf_result({"checks": {}}, CorrectnessSpec()).evaluated == 0
    # Nothing to compare (allclose-only driver) is unverifiable, not a failure.
    passed, detail = determinism_verdict(CorrectnessSpec(), {}, {})
    assert passed and "unverifiable" in detail


def test_probe_catches_an_argv_echo_with_unchanged_outputs():
    base = {"kf_result": {"shape": "rows=6", "digests": {"logits": "d"}}}
    echoed = {"kf_result": {"shape": "rows=48", "digests": {"logits": "d"}}}
    finding = probe_flag_honored("shape", "rows=48", echoed, base, reference_asked="rows=6")
    assert finding is not None and finding.code == "shape_ignored"
    changed = {"kf_result": {"shape": "rows=48", "digests": {"logits": "e"}}}
    assert probe_flag_honored("shape", "rows=48", changed, base, reference_asked="rows=6") is None
    # Echo without digests falls back to comparing the printed correctness lines.
    legacy = {"kf_result": {"shape": "rows=48"}, "signal": "SNR: 55.624550 dB"}
    reference = {"kf_result": {"shape": "rows=6"}, "signal": "SNR: 55.624550 dB"}
    assert probe_flag_honored(
        "shape", "rows=48", legacy, reference, reference_asked="rows=6"
    ).code == "shape_ignored"


def test_probe_accepts_stability_mode_with_identical_deterministic_outputs():
    base = {"kf_result": {"mode": "", "digests": {"logits": "same"}}}
    stability = {
        "kf_result": {"mode": "stability", "digests": {"logits": "same"}}
    }
    assert probe_flag_honored(
        "mode", "stability", stability, base, reference_asked="default"
    ) is None


def test_tensor_digest_is_exact_for_sequences_and_rejects_unknown_objects():
    from kernel_agents.driver_api import tensor_digest

    assert tensor_digest([1, 2]) != tensor_digest([1, 3])
    assert tensor_digest((1, 2)) != tensor_digest([1, 2])
    assert tensor_digest("x" * 5000) != tensor_digest("x" * 4999 + "y")
    with pytest.raises(TypeError, match="cannot digest"):
        tensor_digest(object())
