# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json

import pytest

from aklr.core.validation import command
from aklr.core.validation.command import main


def _statuses(directory):
    report = json.loads((directory / "report.json").read_text())
    return [(validator["name"], validator["status"]) for validator in report["validators"]]


def test_empty_validation_skips_every_validator(empty_repo):
    # command.main is called by aklr/__main__.py. Use its real filesystem output;
    # no bench classes, private imports, or internal replacements enter this test.
    output = empty_repo / "report"
    options = ["--num-trials", "5", "--isolate", "fused_moe", "--isolate", "mla"]
    assert main(["--devices", "0", "--out", str(output), *options]) == 0
    assert _statuses(output) == [
        ("audit", "skipped"),
        ("bench", "skipped"),
        ("sanitize", "skipped"),
        ("verify", "skipped"),
    ]


def test_a_validation_uses_the_prebuilt_kernels(empty_repo, monkeypatch):
    used = []
    monkeypatch.setattr(command, "use_prebuilt", lambda: used.append("prebuilt"))
    assert main(["--devices", "0", "--out", str(empty_repo / "report")]) == 0
    assert used == ["prebuilt"]


@pytest.mark.parametrize(
    ("names", "ran"),
    [
        pytest.param("audit", ["audit"], id="audit_alone"),
        pytest.param("bench", ["bench"], id="bench_alone"),
        pytest.param("sanitize", ["sanitize"], id="sanitize_alone"),
        pytest.param("verify", ["verify"], id="verify_alone"),
        pytest.param("bench,audit", ["bench", "audit"], id="in_the_order_written"),
    ],
)
def test_the_command_runs_exactly_the_validators_named(empty_repo, names, ran):
    output = empty_repo / "report"
    assert main(["--validators", names, "--devices", "0", "--out", str(output)]) == 0
    assert _statuses(output) == [(name, "skipped") for name in ran]


@pytest.mark.parametrize(
    ("names", "message"),
    [
        pytest.param(
            "audit,lint", "unknown Validator: 'lint'; available: audit, bench, sanitize, verify", id="unknown"
        ),
        pytest.param("audit,audit", "validator 'audit' is named twice", id="repeated"),
        pytest.param("", "unknown Validator: ''; available: audit, bench, sanitize, verify", id="empty"),
    ],
)
def test_a_name_that_is_unknown_or_repeated_is_a_usage_error(empty_repo, capsys, names, message):
    with pytest.raises(SystemExit) as exit_info:
        main(["--validators", names, "--out", str(empty_repo / "report")])
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err
    assert not (empty_repo / "report").exists()


@pytest.mark.parametrize("names", ["audit,verify", "audit,sanitize", "sanitize,verify"])
def test_sanitize_and_verify_run_without_a_device(empty_repo, monkeypatch, names):
    monkeypatch.setattr("torch.cuda.device_count", lambda: 0)
    output = empty_repo / "report"
    assert main(["--validators", names, "--out", str(output)]) == 0
    assert _statuses(output) == [(name, "skipped") for name in names.split(",")]
