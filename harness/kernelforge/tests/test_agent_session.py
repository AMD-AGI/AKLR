# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""kernelforge.utils.agent_session: which agent a session runs on, and the Codex session on the engine's ``run_codex_exec``."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from kernelforge.utils.agent_session import AgentRuntime, provider_of, run_session


@pytest.fixture
def codex():
    """The engine's Codex module, which needs the Claude Agent SDK to import."""
    return pytest.importorskip("kernel_agents.orchestrator.codex")


@pytest.mark.parametrize(
    ("model", "backend", "provider"),
    [
        ("", "", "claude"),
        ("claude-opus-4", "", "claude"),
        ("gpt-5", "", "codex"),
        ("claude-opus-4", "codex", "codex"),
        ("gpt-5", "claude", "claude"),
    ],
)
def test_the_provider_is_given_or_read_from_the_models_name(model, backend, provider):
    assert provider_of(model, backend) == provider
    assert AgentRuntime(model=model, backend=backend).provider == provider


def _session(runtime: AgentRuntime, tmp_path: Path, **kwargs):
    return asyncio.run(
        run_session(runtime, system="rules", prompt="task", cwd=tmp_path, add_dirs=["/skill"], **kwargs)
    )


def test_a_codex_session_runs_on_the_engines_codex_exec(codex, monkeypatch, tmp_path: Path):
    calls = []

    async def run_codex_exec(prompt, **kwargs):
        calls.append((prompt, kwargs))
        return codex.CodexExecResult(final_text="the reply", completed=True)

    monkeypatch.setattr(codex, "run_codex_exec", run_codex_exec)
    monkeypatch.setenv("KERNEL_AGENTS_CODEX_RUNTIME", "cli")
    runtime = AgentRuntime(model="gpt-5", effort="high", timeout_sec=77)
    assert _session(runtime, tmp_path) == "the reply"
    [(prompt, kwargs)] = calls
    assert prompt == "rules\n\ntask"
    assert kwargs == {
        "cwd": str(tmp_path),
        "model": "gpt-5",
        "reasoning_effort": "high",
        "timeout_sec": 77,
        "additional_dirs": ["/skill"],
        "runtime": "cli",
    }


def test_a_codex_session_runs_on_the_sdk_unless_told_otherwise(codex, monkeypatch, tmp_path: Path):
    seen = []

    async def run_codex_exec(prompt, **kwargs):
        seen.append(kwargs["runtime"])
        return codex.CodexExecResult(final_text="ok", completed=True)

    monkeypatch.setattr(codex, "run_codex_exec", run_codex_exec)
    monkeypatch.delenv("KERNEL_AGENTS_CODEX_RUNTIME", raising=False)
    _session(AgentRuntime(model="gpt-5"), tmp_path)
    assert seen == ["sdk"]


def test_a_codex_session_that_fails_gives_none_not_an_answer(codex, monkeypatch, tmp_path: Path):
    async def run_codex_exec(prompt, **kwargs):
        raise RuntimeError("codex exec exited 2")

    monkeypatch.setattr(codex, "run_codex_exec", run_codex_exec)
    assert _session(AgentRuntime(model="gpt-5"), tmp_path) is None


def test_a_claude_sdk_error_fails_the_session(monkeypatch, tmp_path: Path):
    sdk = pytest.importorskip("claude_agent_sdk")

    async def broken(*args, **kwargs):
        raise sdk.CLINotFoundError("no claude here")

    monkeypatch.setattr("kernelforge.utils.agent_session._claude", broken)
    assert _session(AgentRuntime(model="claude-opus-4"), tmp_path) is None
