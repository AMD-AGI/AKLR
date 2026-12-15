# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
import os
import subprocess

import pytest

from aklr.core.validation.command import main


@pytest.fixture
def empty_repo(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--allow-empty",
            "-qm",
            "empty repository",
        ],
        check=True,
    )
    (tmp_path / "aklr/plugins").mkdir(parents=True)  # the scope lists the op directories
    monkeypatch.chdir(tmp_path)
    return tmp_path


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


def test_sanitize_and_verify_take_a_worker_limit(empty_repo, monkeypatch):
    monkeypatch.setattr("torch.cuda.device_count", lambda: 0)
    output = empty_repo / "report"
    assert main(["--validators", "sanitize,verify", "--workers", "8", "--out", str(output)]) == 0
    assert _statuses(output) == [("sanitize", "skipped"), ("verify", "skipped")]


def test_a_worker_limit_below_one_is_a_usage_error(empty_repo, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--validators", "sanitize", "--workers", "0", "--out", str(empty_repo / "report")])
    assert exit_info.value.code == 2
    assert "--workers must be at least 1" in capsys.readouterr().err


def _schemas(root, workloads_by_kernel):
    """Schema files of one op under aklr/plugins/aiter; a kernel of None workloads has no sources."""
    op_dir = root / "aklr/plugins/aiter/provider/gemm"
    op_dir.mkdir(parents=True)
    (op_dir / "contract.py").write_text("")
    for name, workloads in workloads_by_kernel.items():
        sources = {} if workloads is None else {"kernel.py": "pass"}
        schema = {"kernel": {"sources": sources}, "workloads": [{}] * (workloads or 1)}
        path = op_dir / "impls/triton" / name / "0123456789abcdef.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(schema))


def _shard(empty_repo, shard, output):
    argv = ["--validators", "sanitize,verify", "--under", "aklr/plugins/aiter", "--shard", shard]
    return main([*argv, "--workers", "2", "--out", str(output)])


@pytest.mark.parametrize(
    ("shard", "kernels"),
    [pytest.param("0/2", ["k_a", "k_d"], id="first"), pytest.param("1/2", ["k_b", "k_c"], id="second")],
)
def test_a_shard_validates_its_share_of_the_scope_by_workloads(empty_repo, monkeypatch, shard, kernels):
    monkeypatch.setattr("torch.cuda.device_count", lambda: 0)
    _schemas(empty_repo, {"k_a": 3, "k_b": 2, "k_c": 2, "k_d": None})
    output = empty_repo / "report"
    _shard(empty_repo, shard, output)
    report = json.loads((output / "report.json").read_text())
    expected = [f"aklr/plugins/aiter/provider/gemm/impls/triton/{k}/0123456789abcdef.json" for k in kernels]
    assert report["schema_paths"] == report["bench_paths"] == expected


def test_a_shard_with_no_schema_skips_sanitize_and_verify(empty_repo, monkeypatch):
    monkeypatch.setattr("torch.cuda.device_count", lambda: 0)
    _schemas(empty_repo, {"k_a": 3, "k_b": 2, "k_c": 2, "k_d": None})
    output = empty_repo / "report"
    assert _shard(empty_repo, "5/6", output) == 0
    assert _statuses(output) == [("sanitize", "skipped"), ("verify", "skipped")]
    assert json.loads((output / "report.json").read_text())["schema_paths"] == []


@pytest.mark.parametrize("shard", ["2/2", "-1/2", "0/0", "1", "a/b"])
def test_a_shard_outside_its_count_is_a_usage_error(empty_repo, capsys, shard):
    with pytest.raises(SystemExit) as exit_info:
        _shard(empty_repo, shard, empty_repo / "report")
    assert exit_info.value.code == 2
    assert "--shard" in capsys.readouterr().err
    assert not (empty_repo / "report").exists()
