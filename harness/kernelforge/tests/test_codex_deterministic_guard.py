# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json

from kernel_agents.config import Config
from kernel_agents.orchestrator import codex


def _jsonl(*events):
    return "\n".join(json.dumps(event) for event in events)


def test_parse_codex_jsonl_collects_command_execution_commands():
    result = codex.parse_codex_jsonl(
        _jsonl(
            {
                "type": "item.completed",
                "item": {
                    "type": "command_execution",
                    "command": ["bash", "-lc", "docker run image pytest -q"],
                },
            },
            {"type": "turn.completed", "usage": {"input_tokens": 1}},
        )
    )

    assert result.commands == ["bash -lc 'docker run image pytest -q'"]


def test_deterministic_guard_blocks_wrapped_docker_benchmarks():
    blocked = codex._first_forbidden_deterministic_command(
        ["bash -lc 'CUDA_VISIBLE_DEVICES=7 docker run bench-image python bench/run.py'"]
    )

    assert blocked is not None
    assert blocked[1] == "docker"


def test_deterministic_guard_blocks_python_pytest_but_allows_readonly_rg():
    assert codex._first_forbidden_deterministic_command(["python -m pytest -q"]) is not None
    assert codex._first_forbidden_deterministic_command(["rg -n pytest tests"]) is None


def test_deterministic_guard_allows_python_that_only_reads_bench_jsonl():
    # A Codex edit turn read the loop's timing records with this heredoc. Reading
    # a bench.jsonl data file does not run a benchmark.
    heredoc = (
        "/usr/bin/bash -lc \"python - <<'PY'\n"
        "import json\n"
        "for line in open('forge_experiments/kernelforge/bench.jsonl'):\n"
        " x=json.loads(line)\n"
        " print({k:v for k,v in x.items() if k.endswith('case_ms')})\n"
        "PY\""
    )
    inline = "python -c \"print(open('forge_experiments/kernelforge/bench.jsonl').read())\""

    assert codex._first_forbidden_deterministic_command([heredoc]) is None
    assert codex._first_forbidden_deterministic_command([inline]) is None


def test_deterministic_guard_still_blocks_python_bench_scripts():
    assert codex._first_forbidden_deterministic_command(["python bench.py --shape 32"]) is not None
    assert codex._first_forbidden_deterministic_command(["bash -lc 'python bench_gemm.py'"]) is not None


def test_guard_is_enabled_by_lean_mode():
    cfg = Config(provider="codex", lean_mode=True)
    result = codex.CodexExecResult(commands=["python bench/verify_decode_prod_sizes.py"])

    try:
        codex._guard_codex_result(cfg, result)
    except RuntimeError as exc:
        assert "KernelForge host runner owns" in str(exc)
    else:
        raise AssertionError("expected deterministic command guard to reject bench command")


def test_from_env_enables_guard_with_lean_mode(monkeypatch):
    monkeypatch.setenv("KERNEL_AGENTS_PROVIDER", "codex")
    monkeypatch.setenv("KERNEL_AGENTS_LEAN_MODE", "1")

    cfg = Config.from_env()

    assert cfg.lean_mode is True
    assert cfg.codex_forbid_deterministic_tests is True
