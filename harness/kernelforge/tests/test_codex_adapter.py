# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Pure tests for the non-interactive Codex CLI adapter."""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import hashlib
import json
import math
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest
import yaml

from kernel_agents.config import Config
from kernel_agents.orchestrator import codex
from kernel_agents.orchestrator.errors import SDKErrorKind, SDKResultError
from kernel_agents.tracker import UsageAccumulator


@pytest.fixture(scope="module", autouse=True)
def _restore_legacy_current_loop():
    """Older repo tests call get_event_loop(); asyncio.run() clears that slot."""
    yield
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    atexit.register(loop.close)


@pytest.fixture(autouse=True)
def _isolate_codex_controller_runtime(monkeypatch):
    """Keep campaign-controller CAS/locks out of the real user state directory."""
    runtime = Path(
        tempfile.mkdtemp(
            prefix=".kernelforge-codex-test-",
            dir=Path.home(),
        )
    )
    runtime.chmod(0o700)
    monkeypatch.setenv("KERNEL_AGENTS_CODEX_CONTROLLER_RUNTIME_DIR", str(runtime))
    yield
    shutil.rmtree(runtime)


def _jsonl(*events: dict) -> bytes:
    return ("\n".join(json.dumps(event) for event in events) + "\n").encode()


class FakeProcess:
    def __init__(self, stdout: bytes = b"", stderr: bytes = b"", returncode: int = 0):
        self.stdout_data = stdout
        self.stderr_data = stderr
        self.returncode = returncode
        self.input = None
        self.killed = False

    async def communicate(self, input=None):
        self.input = input
        return self.stdout_data, self.stderr_data

    def kill(self):
        self.killed = True
        self.returncode = -9


def _assert_process_stopped(pid: int) -> None:
    for _ in range(100):
        if not Path(f"/proc/{pid}").exists():
            return
        time.sleep(0.01)
    pytest.fail(f"process {pid} survived Codex subprocess cleanup")


def _run_with_pidfd_child_watcher(coroutine):
    if not sys.platform.startswith("linux") or not hasattr(os, "pidfd_open"):
        return asyncio.run(coroutine)
    previous = asyncio.get_child_watcher()
    watcher = asyncio.PidfdChildWatcher()
    asyncio.set_child_watcher(watcher)
    try:
        return asyncio.run(coroutine)
    finally:
        watcher.close()
        asyncio.set_child_watcher(previous)


def _write_hanging_fake_codex(path: Path) -> None:
    path.write_text(
        """#!/usr/bin/env python3
import os
import subprocess
import sys
import time

with open(os.environ["FAKE_CODEX_DIRECT_PID"], "w", encoding="ascii") as handle:
    handle.write(str(os.getpid()))
worker = '''
import os
import time

with open(os.environ["FAKE_CODEX_DETACHED_PID"], "w", encoding="ascii") as handle:
    handle.write(str(os.getpid()))
time.sleep(60)
'''
subprocess.Popen(
    [sys.executable, "-c", worker],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
    close_fds=True,
)
deadline = time.monotonic() + 1
while not os.path.exists(os.environ["FAKE_CODEX_DETACHED_PID"]):
    if time.monotonic() >= deadline:
        raise RuntimeError("detached worker did not start")
    time.sleep(0.01)
time.sleep(60)
"""
    )
    path.chmod(0o755)


def test_parse_jsonl_normalizes_messages_usage_and_grounding():
    output = _jsonl(
        {"type": "thread.started", "thread_id": "thread-123"},
        {
            "type": "item.completed",
            "item": {
                "id": "msg-0",
                "type": "agent_message",
                "text": "I will inspect the knowledge base first.",
            },
        },
        {
            "type": "item.completed",
            "item": {
                "id": "cmd-1",
                "type": "command_execution",
                "command": (
                    "sed -n '1,80p' "
                    "/repo/knowledge_base/triton/pitfalls.md "
                    "/repo/knowledge_base/triton/pitfalls.md"
                ),
            },
        },
        {
            "type": "item.completed",
            "item": {"id": "msg-1", "type": "agent_message", "text": "Changed tile size."},
        },
        {
            "type": "turn.completed",
            "usage": {
                "input_tokens": 100,
                "cached_input_tokens": 40,
                "output_tokens": 20,
                "reasoning_output_tokens": 8,
            },
        },
    ).decode()

    result = codex.parse_codex_jsonl("\nnot-json\n" + output)

    assert result.thread_id == "thread-123"
    assert result.completed is True
    assert result.final_text == "Changed tile size."
    assert result.usage["input_tokens"] == 100
    assert result.usage["cached_input_tokens"] == 40
    assert len(result.knowledge_reads) == 1
    assert result.knowledge_reads[0].endswith("knowledge_base/triton/pitfalls.md")
    assert result.malformed_lines == ["not-json"]


def test_run_exec_dispatches_to_sdk_with_compaction_policy(monkeypatch):
    captured = {}

    async def fake_sdk(prompt, **kwargs):
        captured["prompt"] = prompt
        captured.update(kwargs)
        return codex.CodexExecResult(final_text="done", completed=True)

    monkeypatch.setattr(codex, "_run_codex_sdk", fake_sdk)

    result = asyncio.run(
        codex.run_codex_exec(
            "build it",
            cwd="/repo",
            runtime="sdk",
            compact_token_limit=48_000,
        )
    )

    assert result.final_text == "done"
    assert captured["prompt"] == "build it"
    assert captured["compact_token_limit"] == 48_000


def test_prompt_mentions_do_not_count_as_grounding_reads():
    output = _jsonl(
        {
            "type": "item.completed",
            "item": {
                "type": "agent_message",
                "text": "I should read knowledge_base/triton/pitfalls.md.",
            },
        },
        {"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}},
    ).decode()

    assert codex.parse_codex_jsonl(output).knowledge_reads == []


def test_writes_failed_commands_and_output_mentions_do_not_ground():
    output = _jsonl(
        {
            "type": "item.completed",
            "item": {
                "type": "file_change",
                "path": "knowledge_base/triton/pitfalls.md",
            },
        },
        {
            "type": "item.completed",
            "item": {
                "type": "command_execution",
                "command": "echo knowledge_base/triton/pitfalls.md",
                "aggregated_output": "knowledge_base/triton/pitfalls.md",
                "exit_code": 0,
            },
        },
        {
            "type": "item.completed",
            "item": {
                "type": "command_execution",
                "command": "sed -n 1,20p knowledge_base/triton/pitfalls.md",
                "exit_code": 1,
            },
        },
    ).decode()

    assert codex.parse_codex_jsonl(output).knowledge_reads == []


@pytest.mark.parametrize(
    "command",
    [
        "echo cat knowledge_base/triton/pitfalls.md",
        "sed -i s/old/new/ knowledge_base/triton/pitfalls.md",
        "sed -ni s/old/new/ knowledge_base/triton/pitfalls.md",
        "/bin/bash -lc 'sed -Ei s/old/new/ knowledge_base/triton/pitfalls.md'",
        "cat > knowledge_base/triton/pitfalls.md",
        "python -c \"print('rg knowledge_base/triton/pitfalls.md')\"",
        "cat knowledge_base/triton/pitfalls.md | head",
    ],
)
def test_non_read_shell_forms_do_not_count_as_grounding(command):
    output = _jsonl(
        {
            "type": "item.completed",
            "item": {
                "type": "command_execution",
                "command": command,
                "exit_code": 0,
            },
        }
    ).decode()

    assert codex.parse_codex_jsonl(output).knowledge_reads == []


@pytest.mark.parametrize(
    "command",
    [
        "/bin/bash -lc 'sed -n 1,40p knowledge_base/triton/pitfalls.md'",
        [
            "/bin/sh",
            "-c",
            "rg occupancy knowledge_base/shared/gpu_arch_gfx942.md",
        ],
    ],
)
def test_shell_wrapped_read_commands_count_as_grounding(command):
    output = _jsonl(
        {
            "type": "item.completed",
            "item": {
                "type": "command_execution",
                "command": command,
                "exit_code": 0,
            },
        }
    ).decode()

    result = codex.parse_codex_jsonl(output)

    assert len(result.knowledge_reads) == 1
    assert result.knowledge_reads[0].startswith("knowledge_base/")


def test_shell_wrapped_write_command_does_not_count_as_grounding():
    output = _jsonl(
        {
            "type": "item.completed",
            "item": {
                "type": "command_execution",
                "command": ("/bin/bash -lc 'cat > knowledge_base/triton/pitfalls.md'"),
                "exit_code": 0,
            },
        }
    ).decode()

    assert codex.parse_codex_jsonl(output).knowledge_reads == []


def test_mcp_and_dynamic_read_tools_count_as_grounding():
    output = _jsonl(
        {
            "type": "item.completed",
            "item": {
                "type": "mcp_tool_call",
                "tool_name": "mcp__filesystem__read_file",
                "arguments": {
                    "path": "knowledge_base/triton/pitfalls.md",
                },
                "status": "completed",
            },
        },
        {
            "type": "item.completed",
            "item": {
                "type": "dynamic_tool_call",
                "name": "kb.query",
                "input": {
                    "paths": ["knowledge_base/shared/gpu_arch_gfx942.md"],
                },
                "status": "completed",
            },
        },
    ).decode()

    assert codex.parse_codex_jsonl(output).knowledge_reads == [
        "knowledge_base/triton/pitfalls.md",
        "knowledge_base/shared/gpu_arch_gfx942.md",
    ]


def test_command_is_noninteractive_ephemeral_and_least_privilege():
    command = codex.build_codex_command(
        "/fake/codex",
        cwd="/repo",
        model="gpt-test",
        additional_dirs=["/campaign"],
        restrict_tmp=True,
    )

    assert command[:3] == ["/fake/codex", "--ask-for-approval", "never"]
    assert command.count("-c") == 3
    assert "sandbox_workspace_write.writable_roots=[]" in command
    assert "sandbox_workspace_write.exclude_tmpdir_env_var=true" in command
    assert "sandbox_workspace_write.exclude_slash_tmp=true" in command
    assert "exec" in command
    assert "--json" in command
    assert "--ephemeral" in command
    assert "--skip-git-repo-check" in command
    assert command[command.index("--sandbox") + 1] == "workspace-write"
    assert command[command.index("-C") + 1] == "/repo"
    assert command[command.index("--add-dir") + 1] == "/campaign"
    assert command[command.index("--model") + 1] == "gpt-test"
    assert command[-1] == "-"
    assert "danger-full-access" not in command
    assert "--dangerously-bypass-approvals-and-sandbox" not in command


def test_blank_model_is_delegated_to_codex_config():
    command = codex.build_codex_command("/fake/codex", cwd="/repo")
    assert "--model" not in command
    assert "sandbox_workspace_write.exclude_slash_tmp=true" not in command


def test_reasoning_effort_is_an_opt_in_top_level_override():
    default = codex.build_codex_command("/fake/codex", cwd="/repo")
    lean_review = codex.build_codex_command(
        "/fake/codex", cwd="/repo", reasoning_effort="medium"
    )

    assert not any("model_reasoning_effort" in item for item in default)
    override = 'model_reasoning_effort="medium"'
    assert override in lean_review
    assert lean_review.index(override) < lean_review.index("exec")


def test_web_search_is_opt_in_and_precedes_exec():
    regular = codex.build_codex_command("/fake/codex", cwd="/repo")
    scout = codex.build_codex_command(
        "/fake/codex", cwd="/repo", sandbox="read-only", web_search=True
    )

    assert "--search" not in regular
    assert scout.index("--search") < scout.index("exec")


def test_workspace_root_ignores_unrelated_configured_workspace(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    kernel = repo / "src" / "kernel.py"
    kernel.parent.mkdir()
    kernel.write_text("# kernel")
    unrelated = tmp_path / "other"
    unrelated.mkdir()

    assert codex._workspace_root(str(kernel), str(unrelated)) == str(repo)


def test_workspace_root_prefers_nearest_repo_over_broad_config(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    kernel = repo / "kernel.py"
    kernel.write_text("# kernel")

    assert codex._workspace_root(str(kernel), str(tmp_path)) == str(repo)


def test_workspace_root_uses_containing_config_without_git(monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    kernel = workspace / "src" / "kernel.py"
    kernel.parent.mkdir(parents=True)
    kernel.write_text("# kernel")
    original_exists = codex.Path.exists
    monkeypatch.setattr(
        codex.Path,
        "exists",
        lambda path: False if path.name == ".git" else original_exists(path),
    )

    assert codex._workspace_root(str(kernel), str(workspace)) == str(workspace)
    assert codex._workspace_root(str(kernel), "/missing/workspace") == str(kernel.parent)


def test_codex_cli_resolution_honors_explicit_executable(monkeypatch, tmp_path):
    executable = tmp_path / "codex-custom"
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o755)
    monkeypatch.setenv("KERNEL_AGENTS_CODEX_CLI", "/invalid/env/codex")

    assert codex._resolve_codex_cli(str(executable)) == str(executable)


def test_codex_cli_resolution_supports_named_override(monkeypatch):
    monkeypatch.setenv("KERNEL_AGENTS_CODEX_CLI", "company-codex")
    monkeypatch.setattr(
        codex.shutil,
        "which",
        lambda name: "/opt/company/codex" if name == "company-codex" else None,
    )

    assert codex._resolve_codex_cli() == "/opt/company/codex"


def test_codex_cli_resolution_uses_path_then_fails_clearly(monkeypatch):
    for name in (
        "KERNEL_AGENTS_CODEX_CLI",
        "FORGE_CODEX_BIN",
        "CODEX_CLI_PATH",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        codex.shutil,
        "which",
        lambda name: "/usr/local/bin/codex" if name == "codex" else None,
    )
    assert codex._resolve_codex_cli() == "/usr/local/bin/codex"

    monkeypatch.setattr(codex.shutil, "which", lambda name: None)
    monkeypatch.setattr(codex.Path, "is_file", lambda self: False)
    with pytest.raises(RuntimeError, match="Codex provider selected"):
        codex._resolve_codex_cli()


def test_explicit_missing_codex_cli_does_not_fall_back_to_path(monkeypatch):
    monkeypatch.setattr(
        codex.shutil,
        "which",
        lambda name: "/usr/bin/codex" if name == "codex" else None,
    )

    with pytest.raises(RuntimeError, match="configured via argument"):
        codex._resolve_codex_cli("/definitely/missing/pinned-codex")


def test_flat_factory_routes_context_usage_and_grounding(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    kernel = repo / "kernel.py"
    kernel.write_text("x = 1\n")
    usage = UsageAccumulator()
    captured = {}

    async def fake_exec(prompt, **kwargs):
        captured["prompt"] = prompt
        captured["kwargs"] = kwargs
        kernel.write_text("x = 2\n")
        return codex.CodexExecResult(
            final_text="Changed the tile size.",
            knowledge_reads=["knowledge_base/triton/pitfalls.md"],
        )

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "expertise")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    config = Config(
        provider="codex",
        workspace=str(repo),
        codex_model="gpt-test",
        codex_timeout_sec=77,
    )
    agent_fn = codex.make_codex_agent_fn(
        config,
        "program",
        pre_task_context="prior",
        usage=usage,
    )

    rationale = asyncio.run(agent_fn(str(kernel), "history"))

    assert rationale == "Changed the tile size."
    assert captured["kwargs"]["cwd"] == str(repo)
    assert captured["kwargs"]["model"] == "gpt-test"
    assert captured["kwargs"]["timeout_sec"] == 77
    assert captured["kwargs"]["restrict_tmp"] is True
    assert captured["kwargs"]["usage"] is usage
    assert "program" in captured["prompt"] and "prior" in captured["prompt"]
    assert "## Production code quality" in captured["prompt"]
    assert agent_fn.reads_this_call == ["knowledge_base/triton/pitfalls.md"]


def test_flat_factory_forwards_the_campaign_reasoning_effort(monkeypatch, tmp_path):
    kernel = tmp_path / "kernel.py"
    kernel.write_text("x = 1\n")
    efforts = []

    async def fake_exec(prompt, **kwargs):
        efforts.append(kwargs.get("reasoning_effort"))
        kernel.write_text(f"x = {len(efforts) + 1}\n")
        return codex.CodexExecResult(final_text="Changed the tile size.")

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    for effort in ("high", "low"):
        config = Config(provider="codex", workspace=str(tmp_path), lean_effort=effort)
        asyncio.run(codex.make_codex_agent_fn(config, "program")(str(kernel), "history"))

    assert efforts == ["high", "low"]


def test_fellow_context_failure_degrades_to_generic_prompt(monkeypatch, capsys):
    from kernel_agents.fellows import base

    def fail_prompt(*args, **kwargs):
        raise ValueError("bad fellow metadata")

    monkeypatch.setattr(base, "build_single_fellow_prompt", fail_prompt)

    assert codex._single_fellow_context(Config(provider="codex"), "triton-fellow") == ""
    assert "using generic Codex prompt" in capsys.readouterr().err


def test_path_snapshot_restore_handles_links_directories_and_missing(tmp_path):
    target = tmp_path / "target.txt"
    target.write_text("target\n")
    link = tmp_path / "link"
    link.symlink_to("target.txt")
    link_snapshot = codex._path_snapshot(link)
    link.unlink()
    link.write_text("replacement\n")

    codex._restore_path(link, link_snapshot)

    assert link.is_symlink()
    assert link.readlink().as_posix() == "target.txt"

    directory = tmp_path / "directory"
    directory.mkdir()
    directory.chmod(0o750)
    directory_snapshot = codex._path_snapshot(directory)
    directory.rmdir()
    directory.write_text("replacement\n")

    codex._restore_path(directory, directory_snapshot)

    assert directory.is_dir()
    assert directory.stat().st_mode & 0o777 == 0o750

    created = tmp_path / "created"
    missing_snapshot = codex._path_snapshot(created)
    created.mkdir()
    (created / "child").write_text("temporary\n")

    codex._restore_path(created, missing_snapshot)

    assert not created.exists()


def test_flat_factory_restores_target_before_retryable_error(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    kernel = repo / "kernel.py"
    kernel.write_text("original\n")
    sibling = repo / "other.py"
    sibling.write_text("other original\n")
    subprocess.run(
        ["git", "add", "kernel.py", "other.py"],
        cwd=repo,
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-m",
            "baseline",
        ],
        cwd=repo,
        capture_output=True,
        check=True,
    )

    async def fake_exec(prompt, **kwargs):
        kernel.write_text("partial edit\n")
        sibling.write_text("other partial\n")
        (repo / "new_partial.py").write_text("new partial\n")
        await asyncio.to_thread(
            subprocess.run,
            ["git", "add", "-A"],
            cwd=repo,
            check=True,
        )
        raise SDKResultError(SDKErrorKind.TRANSPORT, "connection lost")

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    agent_fn = codex.make_codex_agent_fn(
        Config(provider="codex", workspace=str(repo)),
        "program",
    )

    with pytest.raises(SDKResultError):
        asyncio.run(agent_fn(str(kernel), "history"))

    assert kernel.read_text() == "original\n"
    assert sibling.read_text() == "other original\n"
    assert not (repo / "new_partial.py").exists()
    assert subprocess.check_output(["git", "status", "--short"], cwd=repo, text=True) == ""
    assert agent_fn.reads_this_call == []


def test_flat_factory_rejects_successful_out_of_target_edit(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    kernel = repo / "kernel.py"
    kernel.write_text("original\n")
    sibling = repo / "other.py"
    sibling.write_text("other original\n")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "kernel.py", "other.py"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-m",
            "baseline",
        ],
        cwd=repo,
        capture_output=True,
        check=True,
    )

    async def fake_exec(prompt, **kwargs):
        kernel.write_text("target edit\n")
        sibling.write_text("out of scope\n")
        return codex.CodexExecResult(final_text="done")

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    agent_fn = codex.make_codex_agent_fn(
        Config(provider="codex", workspace=str(repo)),
        "program",
    )

    with pytest.raises(RuntimeError, match="outside the target kernel"):
        asyncio.run(agent_fn(str(kernel), "history"))

    assert kernel.read_text() == "original\n"
    assert sibling.read_text() == "other original\n"
    assert subprocess.check_output(["git", "status", "--short"], cwd=repo, text=True) == ""


def test_flat_factory_rejects_successful_noop(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    kernel = repo / "kernel.py"
    kernel.write_text("original\n")
    subprocess.run(["git", "add", "kernel.py"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-m",
            "baseline",
        ],
        cwd=repo,
        capture_output=True,
        check=True,
    )

    async def fake_exec(prompt, **kwargs):
        return codex.CodexExecResult(final_text="No useful edit found", completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    agent_fn = codex.make_codex_agent_fn(
        Config(provider="codex", workspace=str(repo)),
        "program",
    )

    with pytest.raises(RuntimeError, match="without editing the target kernel"):
        asyncio.run(agent_fn(str(kernel), "history"))

    assert kernel.read_text() == "original\n"
    assert subprocess.check_output(["git", "status", "--short"], cwd=repo, text=True) == ""
    assert agent_fn.reads_this_call == []


def test_flat_factory_preserves_preexisting_dirty_index_state(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    kernel = repo / "kernel.py"
    kernel.write_text("original\n")
    sibling = repo / "other.py"
    sibling.write_text("other original\n")
    subprocess.run(["git", "add", "kernel.py", "other.py"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-m",
            "baseline",
        ],
        cwd=repo,
        capture_output=True,
        check=True,
    )
    sibling.write_text("preexisting user edit\n")
    untracked = repo / "notes.txt"
    untracked.write_text("preexisting untracked file\n")
    status_before = subprocess.check_output(["git", "status", "--short"], cwd=repo, text=True)

    async def fake_exec(prompt, **kwargs):
        kernel.write_text("target edit\n")
        await asyncio.to_thread(
            subprocess.run,
            ["git", "add", "other.py"],
            cwd=repo,
            check=True,
        )
        return codex.CodexExecResult(final_text="done", completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    agent_fn = codex.make_codex_agent_fn(
        Config(provider="codex", workspace=str(repo)),
        "program",
    )

    with pytest.raises(RuntimeError, match="must not stage files"):
        asyncio.run(agent_fn(str(kernel), "history"))

    assert kernel.read_text() == "original\n"
    assert sibling.read_text() == "preexisting user edit\n"
    assert untracked.read_text() == "preexisting untracked file\n"
    assert (
        subprocess.check_output(["git", "status", "--short"], cwd=repo, text=True) == status_before
    )
    assert (
        subprocess.check_output(["git", "diff", "--cached", "--name-only"], cwd=repo, text=True)
        == ""
    )
    assert agent_fn.reads_this_call == []


def test_flat_factory_restores_preexisting_untracked_intent_to_add(
    monkeypatch,
    tmp_path,
):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    kernel = repo / "kernel.py"
    kernel.write_text("original\n")
    subprocess.run(["git", "add", "kernel.py"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-m",
            "baseline",
        ],
        cwd=repo,
        capture_output=True,
        check=True,
    )
    untracked = repo / "notes.txt"
    untracked.write_text("preexisting untracked file\n")
    status_before = subprocess.check_output(["git", "status", "--short"], cwd=repo, text=True)

    async def fake_exec(prompt, **kwargs):
        kernel.write_text("target edit\n")
        await asyncio.to_thread(
            subprocess.run,
            ["git", "add", "-N", "notes.txt"],
            cwd=repo,
            check=True,
        )
        return codex.CodexExecResult(final_text="done", completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    agent_fn = codex.make_codex_agent_fn(
        Config(provider="codex", workspace=str(repo)),
        "program",
    )

    with pytest.raises(RuntimeError, match="must not stage files"):
        asyncio.run(agent_fn(str(kernel), "history"))

    assert kernel.read_text() == "original\n"
    assert untracked.read_text() == "preexisting untracked file\n"
    assert (
        subprocess.check_output(["git", "status", "--short"], cwd=repo, text=True) == status_before
    )
    assert (
        subprocess.check_output(["git", "ls-files", "--stage", "notes.txt"], cwd=repo, text=True)
        == ""
    )
    assert agent_fn.reads_this_call == []


def test_run_exec_sends_prompt_over_stdin_and_accumulates_usage(monkeypatch):
    process = FakeProcess(
        stdout=_jsonl(
            {"type": "thread.started", "thread_id": "t"},
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": "done"},
            },
            {
                "type": "turn.completed",
                "usage": {
                    "input_tokens": 12,
                    "cached_input_tokens": 7,
                    "output_tokens": 3,
                },
            },
        )
    )
    captured = {}

    async def fake_spawn(*argv, **kwargs):
        captured["argv"] = argv
        captured["kwargs"] = kwargs
        if sys.platform.startswith("linux"):
            supervisor_fd = kwargs["pass_fds"][0]
            with pytest.raises(OSError):
                os.write(supervisor_fd, b"mutation")
        return process

    monkeypatch.setattr(codex, "_resolve_codex_cli", lambda explicit="": "/fake/codex")
    monkeypatch.setattr(codex.asyncio, "create_subprocess_exec", fake_spawn)
    usage = UsageAccumulator()

    result = asyncio.run(
        codex.run_codex_exec(
            "secret prompt",
            cwd="/repo",
            model="gpt-test",
            cli_path="/configured/codex",
            usage=usage,
        )
    )

    assert result.final_text == "done"
    assert process.input == b"secret prompt"
    assert "secret prompt" not in captured["argv"]
    assert captured["kwargs"]["stdin"] is asyncio.subprocess.PIPE
    if sys.platform.startswith("linux"):
        assert captured["argv"][:2] == (sys.executable, "-I")
        assert captured["argv"][2].startswith("/proc/self/fd/")
    assert result.usage["input_tokens"] == 12
    assert result.usage["cached_input_tokens"] == 7
    assert result.usage["output_tokens"] == 3
    assert usage.totals()["input_tokens"] == 12
    assert usage.totals()["cache_read_input_tokens"] == 7
    assert usage.totals()["calls"] == 1
    assert usage.totals()["cost_available"] is False


def test_run_exec_real_subprocess_contract(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    additional = tmp_path / "campaign"
    additional.mkdir()
    record = tmp_path / "record.json"
    executable = tmp_path / "fake-codex"
    executable.write_text(
        """#!/usr/bin/env python3
import json
import os
import sys

record = {
    "argv": sys.argv[1:],
    "cwd": os.getcwd(),
    "prompt": sys.stdin.read(),
}
with open(os.environ["FAKE_CODEX_RECORD"], "w", encoding="utf-8") as handle:
    json.dump(record, handle)
print(json.dumps({"type": "thread.started", "thread_id": "fake-thread"}))
print(json.dumps({
    "type": "item.completed",
    "item": {"type": "agent_message", "text": "fake subprocess done"},
}))
print(json.dumps({
    "type": "turn.completed",
    "usage": {
        "input_tokens": 21,
        "cached_input_tokens": 8,
        "output_tokens": 5,
    },
}))
"""
    )
    executable.chmod(0o755)
    monkeypatch.setenv("FAKE_CODEX_RECORD", str(record))
    usage = UsageAccumulator()

    result = _run_with_pidfd_child_watcher(
        codex.run_codex_exec(
            "private prompt \N{SNOWMAN}",
            cwd=str(repo),
            model="gpt-contract",
            cli_path=str(executable),
            additional_dirs=[str(additional)],
            restrict_tmp=True,
            usage=usage,
        )
    )

    observed = json.loads(record.read_text())
    assert observed["prompt"] == "private prompt \N{SNOWMAN}"
    assert observed["argv"][-1] == "-"
    assert observed["argv"][observed["argv"].index("-C") + 1] == str(repo)
    assert observed["argv"][observed["argv"].index("--model") + 1] == "gpt-contract"
    assert observed["argv"][observed["argv"].index("--add-dir") + 1] == str(additional)
    assert "private prompt" not in observed["argv"]
    assert result.thread_id == "fake-thread"
    assert result.final_text == "fake subprocess done"
    assert result.completed is True
    assert usage.totals()["calls"] == 1
    assert usage.totals()["cache_read_input_tokens"] == 8


@pytest.mark.parametrize("status", [124, 125])
@pytest.mark.skipif(
    not sys.platform.startswith("linux") or not hasattr(os, "pidfd_open"),
    reason="Codex descendant containment requires Linux pidfds",
)
def test_run_exec_does_not_confuse_child_status_with_supervisor_status(
    monkeypatch,
    tmp_path,
    status,
):
    executable = tmp_path / "fake-codex"
    executable.write_text(
        """#!/usr/bin/env python3
import os
import sys

sys.exit(int(os.environ["FAKE_CODEX_EXIT_STATUS"]))
"""
    )
    executable.chmod(0o755)
    monkeypatch.setenv("FAKE_CODEX_EXIT_STATUS", str(status))

    with pytest.raises(SDKResultError) as exc_info:
        _run_with_pidfd_child_watcher(
            codex.run_codex_exec(
                "prompt",
                cwd=str(tmp_path),
                cli_path=str(executable),
                timeout_sec=2,
            )
        )

    assert exc_info.value.kind is SDKErrorKind.UNKNOWN
    assert exc_info.value.retryable is True
    assert f"reserved status {status}" in str(exc_info.value)


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or not hasattr(os, "pidfd_open"),
    reason="Codex descendant containment requires Linux pidfds",
)
def test_run_exec_does_not_wait_for_background_pipe_holder(monkeypatch, tmp_path):
    pid_path = tmp_path / "background.pid"
    executable = tmp_path / "fake-codex"
    executable.write_text(
        """#!/usr/bin/env python3
import json
import os
import subprocess
import sys

child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
with open(os.environ["FAKE_CODEX_CHILD_PID"], "w", encoding="ascii") as handle:
    handle.write(str(child.pid))
print(json.dumps({"type": "thread.started", "thread_id": "background"}))
print(json.dumps({
    "type": "item.completed",
    "item": {"type": "agent_message", "text": "background cleaned"},
}))
print(json.dumps({"type": "turn.completed", "usage": {}}))
"""
    )
    executable.chmod(0o755)
    monkeypatch.setenv("FAKE_CODEX_CHILD_PID", str(pid_path))

    result = _run_with_pidfd_child_watcher(
        codex.run_codex_exec(
            "prompt",
            cwd=str(tmp_path),
            cli_path=str(executable),
            timeout_sec=2,
        )
    )

    assert result.final_text == "background cleaned"
    _assert_process_stopped(int(pid_path.read_text()))


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or not hasattr(os, "pidfd_open"),
    reason="Codex descendant containment requires Linux pidfds",
)
def test_run_exec_stops_detached_setsid_descendant(monkeypatch, tmp_path):
    pid_path = tmp_path / "detached.pid"
    sentinel = tmp_path / "detached-alive"
    executable = tmp_path / "fake-codex"
    executable.write_text(
        """#!/usr/bin/env python3
import json
import os
import subprocess
import sys
import time

worker = '''
import os
import time

with open(os.environ["FAKE_CODEX_DETACHED_PID"], "w", encoding="ascii") as handle:
    handle.write(str(os.getpid()))
while True:
    with open(os.environ["FAKE_CODEX_SENTINEL"], "ab", buffering=0) as handle:
        handle.write(b"x")
    time.sleep(0.01)
'''
subprocess.Popen(
    [sys.executable, "-c", worker],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
    close_fds=True,
)
deadline = time.monotonic() + 1
while not os.path.exists(os.environ["FAKE_CODEX_DETACHED_PID"]):
    if time.monotonic() >= deadline:
        raise RuntimeError("detached worker did not start")
    time.sleep(0.01)
print(json.dumps({"type": "thread.started", "thread_id": "detached"}))
print(json.dumps({
    "type": "item.completed",
    "item": {"type": "agent_message", "text": "detached cleaned"},
}))
print(json.dumps({"type": "turn.completed", "usage": {}}))
"""
    )
    executable.chmod(0o755)
    monkeypatch.setenv("FAKE_CODEX_DETACHED_PID", str(pid_path))
    monkeypatch.setenv("FAKE_CODEX_SENTINEL", str(sentinel))

    result = _run_with_pidfd_child_watcher(
        codex.run_codex_exec(
            "prompt",
            cwd=str(tmp_path),
            cli_path=str(executable),
            timeout_sec=2,
        )
    )

    assert result.final_text == "detached cleaned"
    pid = int(pid_path.read_text())
    _assert_process_stopped(pid)
    size = sentinel.stat().st_size
    time.sleep(0.05)
    assert sentinel.stat().st_size == size


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or not hasattr(os, "pidfd_open"),
    reason="Codex descendant containment requires Linux pidfds",
)
def test_run_exec_timeout_stops_direct_and_detached_processes(monkeypatch, tmp_path):
    direct_pid_path = tmp_path / "direct.pid"
    detached_pid_path = tmp_path / "detached.pid"
    executable = tmp_path / "fake-codex"
    _write_hanging_fake_codex(executable)
    monkeypatch.setenv("FAKE_CODEX_DIRECT_PID", str(direct_pid_path))
    monkeypatch.setenv("FAKE_CODEX_DETACHED_PID", str(detached_pid_path))

    started = time.monotonic()
    with pytest.raises(SDKResultError) as exc_info:
        _run_with_pidfd_child_watcher(
            codex.run_codex_exec(
                "prompt",
                cwd=str(tmp_path),
                cli_path=str(executable),
                timeout_sec=1,
            )
        )

    assert exc_info.value.kind is SDKErrorKind.TRANSPORT
    assert time.monotonic() - started < 5
    _assert_process_stopped(int(direct_pid_path.read_text()))
    _assert_process_stopped(int(detached_pid_path.read_text()))


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or not hasattr(os, "pidfd_open"),
    reason="Codex descendant containment requires Linux pidfds",
)
def test_run_exec_cancellation_stops_direct_and_detached_processes(monkeypatch, tmp_path):
    direct_pid_path = tmp_path / "direct.pid"
    detached_pid_path = tmp_path / "detached.pid"
    executable = tmp_path / "fake-codex"
    _write_hanging_fake_codex(executable)
    monkeypatch.setenv("FAKE_CODEX_DIRECT_PID", str(direct_pid_path))
    monkeypatch.setenv("FAKE_CODEX_DETACHED_PID", str(detached_pid_path))

    async def cancel_running_exec():
        task = asyncio.create_task(
            codex.run_codex_exec(
                "prompt",
                cwd=str(tmp_path),
                cli_path=str(executable),
                timeout_sec=30,
            )
        )
        deadline = asyncio.get_running_loop().time() + 2
        while not direct_pid_path.exists() or not detached_pid_path.exists():
            if asyncio.get_running_loop().time() >= deadline:
                pytest.fail("fake Codex process tree did not start")
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    _run_with_pidfd_child_watcher(cancel_running_exec())
    _assert_process_stopped(int(direct_pid_path.read_text()))
    _assert_process_stopped(int(detached_pid_path.read_text()))


def test_spawn_file_not_found_is_normalized(monkeypatch):
    async def missing_spawn(*args, **kwargs):
        raise FileNotFoundError("gone after resolution")

    monkeypatch.setattr(codex, "_resolve_codex_cli", lambda explicit="": "/gone/codex")
    monkeypatch.setattr(codex.asyncio, "create_subprocess_exec", missing_spawn)

    with pytest.raises(RuntimeError, match="Codex CLI not found at '/gone/codex'"):
        asyncio.run(codex.run_codex_exec("prompt", cwd="/repo"))


def test_external_cancellation_kills_and_reaps(monkeypatch):
    class CountingProcess(FakeProcess):
        def __init__(self):
            super().__init__()
            self.communicate_calls = 0

        async def communicate(self, input=None):
            self.communicate_calls += 1
            return await super().communicate(input)

    process = CountingProcess()

    async def fake_spawn(*args, **kwargs):
        return process

    async def cancelled_wait(awaitable, timeout):
        awaitable.close()
        raise asyncio.CancelledError

    monkeypatch.setattr(
        codex,
        "_resolve_codex_cli",
        lambda explicit="": "/fake/codex",
    )
    monkeypatch.setattr(codex.asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(codex.asyncio, "wait_for", cancelled_wait)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(codex.run_codex_exec("prompt", cwd="/repo"))

    assert process.killed is True
    assert process.communicate_calls == 1


def test_communicate_error_kills_and_reaps(monkeypatch):
    class CountingProcess(FakeProcess):
        def __init__(self):
            super().__init__()
            self.communicate_calls = 0

        async def communicate(self, input=None):
            self.communicate_calls += 1
            return await super().communicate(input)

    process = CountingProcess()

    async def fake_spawn(*args, **kwargs):
        return process

    async def failed_wait(awaitable, timeout):
        awaitable.close()
        raise OSError("pipe failed")

    monkeypatch.setattr(
        codex,
        "_resolve_codex_cli",
        lambda explicit="": "/fake/codex",
    )
    monkeypatch.setattr(codex.asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(codex.asyncio, "wait_for", failed_wait)

    with pytest.raises(OSError, match="pipe failed"):
        asyncio.run(codex.run_codex_exec("prompt", cwd="/repo"))

    assert process.killed is True
    assert process.communicate_calls == 1


def test_turn_failure_is_classified_even_with_zero_exit(monkeypatch):
    process = FakeProcess(
        stdout=_jsonl(
            {"type": "turn.failed", "error": {"message": "429 rate limit"}},
        )
    )

    async def fake_spawn(*args, **kwargs):
        return process

    monkeypatch.setattr(codex, "_resolve_codex_cli", lambda explicit="": "/fake/codex")
    monkeypatch.setattr(codex.asyncio, "create_subprocess_exec", fake_spawn)

    with pytest.raises(SDKResultError) as exc_info:
        asyncio.run(codex.run_codex_exec("prompt", cwd="/repo"))
    assert exc_info.value.kind is SDKErrorKind.RATE_LIMIT
    assert exc_info.value.retryable is True


def test_nonzero_exit_includes_bounded_stderr(monkeypatch):
    process = FakeProcess(stderr=b"authentication required", returncode=1)

    async def fake_spawn(*args, **kwargs):
        return process

    monkeypatch.setattr(codex, "_resolve_codex_cli", lambda explicit="": "/fake/codex")
    monkeypatch.setattr(codex.asyncio, "create_subprocess_exec", fake_spawn)

    with pytest.raises(SDKResultError) as exc_info:
        asyncio.run(codex.run_codex_exec("prompt", cwd="/repo"))
    assert exc_info.value.kind is SDKErrorKind.AUTH
    assert "authentication required" in str(exc_info.value)


def test_nonzero_exit_keeps_the_final_stderr_diagnostic(monkeypatch):
    process = FakeProcess(
        stderr=("noise-" * 400 + "authentication required").encode(),
        returncode=1,
    )

    async def fake_spawn(*args, **kwargs):
        return process

    monkeypatch.setattr(codex, "_resolve_codex_cli", lambda explicit="": "/fake/codex")
    monkeypatch.setattr(codex.asyncio, "create_subprocess_exec", fake_spawn)

    with pytest.raises(SDKResultError) as exc_info:
        asyncio.run(codex.run_codex_exec("prompt", cwd="/repo"))
    assert exc_info.value.kind is SDKErrorKind.AUTH
    assert "authentication required" in str(exc_info.value)


def test_containment_failure_is_not_retryable(monkeypatch):
    process = FakeProcess(
        stderr=b"descendant cleanup timed out",
        returncode=codex._CODEX_SUPERVISOR_FAILURE_EXIT,
    )

    async def fake_spawn(*args, **kwargs):
        return process

    monkeypatch.setattr(codex, "_resolve_codex_cli", lambda explicit="": "/fake/codex")
    monkeypatch.setattr(codex.asyncio, "create_subprocess_exec", fake_spawn)

    with pytest.raises(RuntimeError, match="subprocess containment failed") as exc_info:
        asyncio.run(codex.run_codex_exec("prompt", cwd="/repo"))
    assert not isinstance(exc_info.value, SDKResultError)


def test_timeout_kills_and_reaps_process(monkeypatch):
    process = FakeProcess()

    async def fake_spawn(*args, **kwargs):
        return process

    async def fake_wait_for(awaitable, timeout):
        awaitable.close()
        raise asyncio.TimeoutError

    monkeypatch.setattr(codex, "_resolve_codex_cli", lambda explicit="": "/fake/codex")
    monkeypatch.setattr(codex.asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(codex.asyncio, "wait_for", fake_wait_for)

    with pytest.raises(SDKResultError) as exc_info:
        asyncio.run(codex.run_codex_exec("prompt", cwd="/repo", timeout_sec=1))
    assert exc_info.value.kind is SDKErrorKind.TRANSPORT
    assert process.killed is True


def test_empty_or_all_malformed_output_is_an_error(monkeypatch):
    process = FakeProcess(stdout=b"warning, not JSON\n")

    async def fake_spawn(*args, **kwargs):
        return process

    monkeypatch.setattr(codex, "_resolve_codex_cli", lambda explicit="": "/fake/codex")
    monkeypatch.setattr(codex.asyncio, "create_subprocess_exec", fake_spawn)

    with pytest.raises(SDKResultError, match="no JSONL events"):
        asyncio.run(codex.run_codex_exec("prompt", cwd="/repo"))


def test_nonterminal_jsonl_is_an_error(monkeypatch):
    process = FakeProcess(
        stdout=_jsonl(
            {"type": "thread.started", "thread_id": "t"},
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": "partial"},
            },
        )
    )

    async def fake_spawn(*args, **kwargs):
        return process

    monkeypatch.setattr(codex, "_resolve_codex_cli", lambda explicit="": "/fake/codex")
    monkeypatch.setattr(codex.asyncio, "create_subprocess_exec", fake_spawn)

    with pytest.raises(SDKResultError, match=r"without a terminal turn\.completed"):
        asyncio.run(codex.run_codex_exec("prompt", cwd="/repo"))


def _trio_test_kb(tmp_path):
    kb = tmp_path / "knowledge_base"
    (kb / "triton").mkdir(parents=True)
    (kb / "triton" / "pitfalls.md").write_text("avoid bad tiles\n")
    return kb


def test_codex_trio_preloads_all_required_grounding_files(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    kernel = repo / "kernel.py"
    kernel.write_text("x = 1\n")
    kb = _trio_test_kb(tmp_path)
    (kb / "shared").mkdir()
    arch_file = kb / "shared" / "gpu_arch_gfx950.md"
    arch_file.write_text("architecture limits\n")
    responses = iter(
        [
            codex.CodexExecResult(
                final_text="CHANGE: fully grounded",
            ),
            codex.CodexExecResult(final_text="VERDICT: APPROVE"),
            codex.CodexExecResult(final_text="IMPLEMENTED: changed the tile"),
            codex.CodexExecResult(final_text="VERDICT: APPROVE"),
        ]
    )
    calls = []

    async def fake_exec(prompt, **kwargs):
        calls.append((prompt, kwargs["sandbox"], kwargs["additional_dirs"]))
        if len(calls) == 3:
            kernel.write_text("x = 2\n")
        return next(responses)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    config = Config(
        provider="codex",
        workspace=str(repo),
        gpu_target="gfx942",
        knowledge_dir=kb,
    )
    agent_fn = codex.make_codex_trio_agent_fn(
        config=config,
        program_md="program",
        fellow_name="triton-fellow",
    )

    profiler_evidence = '{"counters":{"SQ_WAIT_INST_ANY":123},"diagnosis":"MEMORY-BOUND"}'
    rationale = asyncio.run(
        agent_fn(str(kernel), f"[PROFILER EVIDENCE] {profiler_evidence}\nhistory")
    )

    assert "codex trio" in rationale
    assert len(calls) == 4
    assert calls[0][1] == "read-only"
    assert calls[0][2] == [str(kb.resolve())]
    assert profiler_evidence in calls[0][0]
    assert str((kb / "triton" / "pitfalls.md").resolve()) in calls[0][0]
    assert str(arch_file.resolve()) in calls[0][0]
    assert "avoid bad tiles" in calls[0][0]
    assert "architecture limits" in calls[0][0]
    assert all("## Production code quality" in prompt for prompt, _, _ in calls)
    assert all("ungrounded PLAN" not in prompt for prompt, _, _ in calls)
    assert calls[2][1] == "workspace-write"
    assert calls[2][2] is None
    assert "Do not issue `VERDICT: REVISE` solely because" in calls[3][0]
    assert "mandatory post-trio validation gates" in calls[3][0]
    assert agent_fn.reads_this_call == [
        str((kb / "triton" / "pitfalls.md").resolve()),
        str(arch_file.resolve()),
    ]


def test_codex_trio_patch_only_keeps_all_roles_read_only(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.check_call(["git", "init", "-q"], cwd=repo)
    kernel = repo / "kernel.cu"
    old = "__global__ void decode_target(int *x) { x[0] += 1; }\n"
    new = "__global__ void decode_target(int *x) { x[0] += 2; }\n"
    kernel.write_text("int unrelated = 7;\n" + old)
    launcher = repo / "launcher.py"
    launcher.write_text("ENABLED = False\n")
    subprocess.check_call(["git", "add", "kernel.cu", "launcher.py"], cwd=repo)
    subprocess.check_call(
        [
            "git", "-c", "user.name=KernelForge", "-c",
            "user.email=kernelforge@example.invalid", "commit", "-qm", "base",
        ],
        cwd=repo,
    )
    kb = tmp_path / "knowledge_base"
    kb.mkdir()
    patch_response = "```json\n" + json.dumps({
        "patch_bundle": [
            {
                "path": "kernel.cu",
                "search": old,
                "replace": new,
            },
            {
                "path": "launcher.py",
                "search": "ENABLED = False\n",
                "replace": "ENABLED = True\n",
            },
        ],
        "rationale": "reduce the measured handoff",
        "rewrite_reason": "replace producer handoff ownership",
    }) + "\n```"
    responses = iter([
        codex.CodexExecResult(final_text="CHANGE: update decode_target"),
        codex.CodexExecResult(final_text="VERDICT: APPROVE"),
        codex.CodexExecResult(final_text=patch_response),
        codex.CodexExecResult(final_text="VERDICT: APPROVE"),
    ])
    calls = []

    async def fake_exec(prompt, **kwargs):
        calls.append((prompt, kwargs))
        return next(responses)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    config = Config(
        provider="codex",
        workspace=str(repo),
        gpu_target="gfx950",
        knowledge_dir=kb,
        codex_patch_only=True,
        codex_patch_only_extra_files="launcher.py",
        lean_mode=True,
    )
    agent_fn = codex.make_codex_trio_agent_fn(
        config=config,
        program_md="Optimize `decode_target` from measured PMC evidence.",
        fellow_name="triton-fellow",
    )

    rationale = asyncio.run(agent_fn(str(kernel), "[PROFILER EVIDENCE] measured"))

    assert "reduce the measured handoff" in rationale
    assert agent_fn.last_rewrite_reason == "replace producer handoff ownership"
    assert kernel.read_text() == "int unrelated = 7;\n" + new
    assert launcher.read_text() == "ENABLED = True\n"
    assert len(calls) == 4
    assert all(kwargs["sandbox"] == "read-only" for _, kwargs in calls)
    assert [kwargs["usage_label"] for _, kwargs in calls] == [
        "trio_plan",
        "trio_design_critic_0",
        "trio_implementation",
        "trio_impl_critic_0",
    ]
    assert [kwargs.get("reasoning_effort", "") for _, kwargs in calls] == [
        "medium",
        "medium",
        "",
        "medium",
    ]
    assert "Host-selected target excerpt" in calls[0][0]
    assert "decode_target" in calls[0][0]
    assert (
        "final roofline target is not automatically a per-candidate"
        in calls[1][0]
    )
    assert "host KEEP gate remains authoritative" in calls[1][0]
    assert "Do not request a source diff" in calls[1][0]
    assert "cannot run tools or collect new measurements" in calls[1][0]
    assert "Use FIXABLE only" in calls[1][0]
    assert "explicitly labels host-proven" in calls[1][0]
    assert "Host-captured kernel diff" in calls[3][0]
    assert "+__global__ void decode_target" in calls[3][0]
    assert "+++ b/launcher.py" in calls[3][0]


def test_codex_trio_patch_only_revision_replaces_rejected_draft(
    monkeypatch, tmp_path
):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.check_call(["git", "init", "-q"], cwd=repo)
    kernel = repo / "kernel.py"
    kernel.write_text("value = 1\n")
    subprocess.check_call(["git", "add", "kernel.py"], cwd=repo)
    subprocess.check_call(
        [
            "git", "-c", "user.name=KernelForge", "-c",
            "user.email=kernelforge@example.invalid", "commit", "-qm", "base",
        ],
        cwd=repo,
    )
    kb = tmp_path / "knowledge_base"
    kb.mkdir()

    def patch(value):
        return "```json\n" + json.dumps({
            "patch_bundle": [{
                "path": "kernel.py",
                "search": "value = 1\n",
                "replace": f"value = {value}\n",
            }],
            "rationale": "reduce the measured wait gap",
        }) + "\n```"

    responses = iter([
        codex.CodexExecResult(final_text="CHANGE: revise the wait schedule"),
        codex.CodexExecResult(final_text="VERDICT: APPROVE"),
        codex.CodexExecResult(final_text=patch(2)),
        codex.CodexExecResult(final_text="VERDICT: REVISE\nBLOCKER: wrong count"),
        codex.CodexExecResult(final_text=patch(3)),
        codex.CodexExecResult(final_text="VERDICT: APPROVE"),
    ])

    prompts = []

    async def fake_exec(prompt, **kwargs):
        prompts.append(prompt)
        return next(responses)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    agent_fn = codex.make_codex_trio_agent_fn(
        Config(
            provider="codex",
            workspace=str(repo),
            knowledge_dir=kb,
            codex_patch_only=True,
            lean_mode=True,
        ),
        "Reduce the measured wait gap.",
        fellow_name="flydsl-fellow",
    )

    rationale = asyncio.run(agent_fn(str(kernel), "[PROFILER EVIDENCE] measured"))

    assert "impl=APPROVE" in rationale
    assert kernel.read_text() == "value = 3\n"
    assert "## Rejected candidate diff" in prompts[4]
    assert "+value = 2" in prompts[4]


def test_codex_trio_approved_no_patch_stops_before_implementation(
    monkeypatch,
    tmp_path,
):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.check_call(["git", "init", "-q"], cwd=repo)
    kernel = repo / "kernel.py"
    kernel.write_text("x = 1\n")
    subprocess.check_call(["git", "add", "kernel.py"], cwd=repo)
    subprocess.check_call(
        [
            "git", "-c", "user.name=KernelForge", "-c",
            "user.email=kernelforge@example.invalid", "commit", "-qm", "base",
        ],
        cwd=repo,
    )
    kb = tmp_path / "knowledge_base"
    kb.mkdir()
    responses = iter([
        codex.CodexExecResult(
            final_text=(
                "ROOFLINE: measured\n"
                "GAP_DISTRIBUTION: handoff 55%\n"
                "CHANGE: NO_PATCH - no safe grid-wide publication primitive"
            )
        ),
        codex.CodexExecResult(final_text="VERDICT: APPROVE"),
    ])
    calls = []

    async def fake_exec(prompt, **kwargs):
        calls.append((prompt, kwargs))
        return next(responses)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    config = Config(
        provider="codex",
        workspace=str(repo),
        gpu_target="gfx950",
        knowledge_dir=kb,
        codex_patch_only=True,
        lean_mode=True,
    )
    agent_fn = codex.make_codex_trio_agent_fn(
        config=config,
        program_md="Reduce the measured decode handoff gap.",
        fellow_name="flydsl-fellow",
    )

    rationale = asyncio.run(agent_fn(str(kernel), "[PROFILER EVIDENCE] measured"))

    assert "plan=APPROVE no-change" in rationale
    assert "no safe grid-wide publication primitive" in rationale
    assert kernel.read_text() == "x = 1\n"
    assert agent_fn.no_change_this_call is True
    assert len(calls) == 2
    assert [kwargs["usage_label"] for _, kwargs in calls] == [
        "trio_plan",
        "trio_design_critic_0",
    ]
    assert "CHANGE: NO_PATCH" in calls[0][0]


def test_codex_trio_fatal_design_rejection_stops_before_revision(
    monkeypatch,
    tmp_path,
):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    kernel = repo / "kernel.py"
    kernel.write_text("x = 1\n")
    kb = tmp_path / "knowledge_base"
    kb.mkdir()
    responses = iter([
        codex.CodexExecResult(final_text="CHANGE: repeat a closed lever"),
        codex.CodexExecResult(
            final_text="VERDICT: REVISE\nREVISE_CLASS: FATAL\nClosed family."
        ),
    ])
    calls = []

    async def fake_exec(prompt, **kwargs):
        calls.append(kwargs["usage_label"])
        return next(responses)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    config = Config(
        provider="codex",
        workspace=str(repo),
        gpu_target="gfx950",
        knowledge_dir=kb,
    )
    agent_fn = codex.make_codex_trio_agent_fn(
        config=config,
        program_md="program",
        fellow_name="triton-fellow",
    )

    rationale = asyncio.run(agent_fn(str(kernel), "history"))

    assert "plan=REJECT no-change rounds=1" in rationale
    assert "Closed family" in rationale
    assert agent_fn.no_change_this_call is True
    assert agent_fn.no_candidate_status == "design_rejected"
    assert calls == ["trio_plan", "trio_design_critic_0"]


def test_codex_trio_host_rejects_plan_outside_selected_mechanism(
    monkeypatch,
    tmp_path,
):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    kernel = repo / "kernel.py"
    kernel.write_text("x = 1\n")
    kb = tmp_path / "knowledge_base"
    kb.mkdir()
    calls = []
    prompts = []

    async def fake_exec(prompt, **kwargs):
        calls.append(kwargs["usage_label"])
        prompts.append(prompt)
        return codex.CodexExecResult(
            final_text="CHANGE: replace staging with global_load_lds"
        )

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    config = Config(
        provider="codex",
        workspace=str(repo),
        gpu_target="gfx950",
        knowledge_dir=kb,
    )
    agent_fn = codex.make_codex_trio_agent_fn(
        config=config,
        program_md="program",
        fellow_name="triton-fellow",
        required_plan_terms=("address", "lifetime"),
        forbidden_plan_terms=("global_load_lds",),
    )

    rationale = asyncio.run(agent_fn(str(kernel), "history"))

    assert "plan=REJECT host-policy" in rationale
    assert "missing required term(s): address, lifetime" in rationale
    assert "used forbidden term(s): global_load_lds" in rationale
    assert agent_fn.no_change_this_call is True
    assert agent_fn.no_candidate_status == "design_rejected"
    assert calls == ["trio_plan"]
    assert "Host-selected mechanism policy" in prompts[0]
    assert "Required CHANGE terms: address, lifetime" in prompts[0]
    assert "Forbidden CHANGE terms: global_load_lds" in prompts[0]


def test_codex_lean_trio_bounds_reused_context(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    kernel = repo / "kernel.py"
    kernel.write_text("x = 1\n")
    kb = _trio_test_kb(tmp_path)
    hidden_kb = "KB_RAW_MIDDLE"
    (kb / "triton" / "pitfalls.md").write_text(
        "A" * 4000 + hidden_kb + "Z" * 6000
    )
    responses = iter(
        [
            codex.CodexExecResult(final_text="CHANGE: bounded plan"),
            codex.CodexExecResult(final_text="VERDICT: APPROVE"),
            codex.CodexExecResult(final_text="IMPLEMENTED: bounded edit"),
            codex.CodexExecResult(final_text="VERDICT: APPROVE"),
        ]
    )
    calls = []

    async def fake_exec(prompt, **kwargs):
        calls.append(prompt)
        if len(calls) == 3:
            kernel.write_text("x = 2\n")
        return next(responses)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    program_secret = "PROGRAM_RAW_MIDDLE"
    prior_secret = "PRIOR_RAW_MIDDLE"
    config = Config(
        provider="codex",
        workspace=str(repo),
        knowledge_dir=kb,
        lean_mode=True,
        lean_max_program_chars=500,
        lean_max_context_chars=400,
    )
    agent_fn = codex.make_codex_trio_agent_fn(
        config,
        "P" * 1000 + program_secret + "Q" * 1000,
        fellow_name="triton-fellow",
        pre_task_context="A" * 1000 + prior_secret + "Z" * 1000,
    )

    asyncio.run(agent_fn(str(kernel), "[PROFILER EVIDENCE] compact profile"))

    assert len(calls) == 4
    assert all(program_secret not in prompt for prompt in calls)
    assert all(prior_secret not in prompt for prompt in calls)
    assert hidden_kb not in calls[0]
    assert "compacted by KernelForge lean mode" in calls[0]


def test_codex_trio_retries_one_transient_query_failure(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    kernel = repo / "kernel.py"
    kernel.write_text("x = 1\n")
    kb = _trio_test_kb(tmp_path)
    responses = iter(
        [
            codex.CodexExecResult(final_text="CHANGE: retry worked"),
            codex.CodexExecResult(final_text="VERDICT: APPROVE"),
            codex.CodexExecResult(final_text="IMPLEMENTED: changed the tile"),
            codex.CodexExecResult(final_text="VERDICT: APPROVE"),
        ]
    )
    attempts = 0

    async def fake_exec(prompt, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError()
        if attempts == 4:
            kernel.write_text("x = 2\n")
        return next(responses)

    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    monkeypatch.setattr(codex.asyncio, "sleep", no_sleep)
    config = Config(
        provider="codex",
        workspace=str(repo),
        knowledge_dir=kb,
    )
    agent_fn = codex.make_codex_trio_agent_fn(
        config=config,
        program_md="program",
        fellow_name="triton-fellow",
    )

    rationale = asyncio.run(agent_fn(str(kernel), "history"))

    assert "retry worked" not in rationale
    assert "changed the tile" in rationale
    assert attempts == 5


def test_codex_trio_runs_profile_and_both_revision_rounds(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    kernel = repo / "kernel.py"
    kernel.write_text("original\n")
    subprocess.run(["git", "add", "kernel.py"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-m",
            "baseline",
        ],
        cwd=repo,
        capture_output=True,
        check=True,
    )
    driver = repo / "driver.py"
    driver.write_text(
        "import sys\n"
        "assert sys.argv[1:] == ['--profile', '--shape', 'm=128,n=256']\n"
        "print('PMC: memory-bound')\n"
    )
    responses = [
        codex.CodexExecResult(
            final_text="CHANGE: initial",
            knowledge_reads=["knowledge_base/triton/pitfalls.md"],
        ),
        codex.CodexExecResult(final_text="VERDICT: REVISE\nBLOCKER: vector width"),
        codex.CodexExecResult(
            final_text="CHANGE: revised vector width",
            knowledge_reads=["knowledge_base/shared/gpu_arch_gfx942.md"],
        ),
        codex.CodexExecResult(final_text="VERDICT: APPROVE"),
        codex.CodexExecResult(final_text="IMPLEMENTED: draft vector path"),
        codex.CodexExecResult(final_text="VERDICT: REVISE\nBLOCKER: tail mask"),
        codex.CodexExecResult(final_text="IMPLEMENTED: fixed vector path"),
        codex.CodexExecResult(final_text="VERDICT: APPROVE"),
    ]
    calls = []

    async def fake_exec(prompt, **kwargs):
        calls.append((prompt, kwargs["sandbox"]))
        if len(calls) == 5:
            kernel.write_text("draft\n")
        elif len(calls) == 7:
            kernel.write_text("fixed\n")
        return responses[len(calls) - 1]

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    kb = _trio_test_kb(tmp_path)
    agent_fn = codex.make_codex_trio_agent_fn(
        Config(
            provider="codex",
            workspace=str(repo),
            gpu_target="gfx942",
            knowledge_dir=kb,
        ),
        "program",
        driver_script=str(driver),
        primary_shape={"m": 128, "n": 256},
    )

    rationale = asyncio.run(agent_fn(str(kernel), "history"))

    assert rationale == ("[codex trio plan=APPROVE impl=APPROVE] fixed vector path")
    assert kernel.read_text() == "fixed\n"
    assert len(calls) == 8
    assert "PMC: memory-bound" in calls[0][0]
    assert calls[2][1] == "read-only"
    assert calls[4][1] == "workspace-write"
    assert calls[6][1] == "workspace-write"
    assert agent_fn.reads_this_call == [
        str((kb / "triton" / "pitfalls.md").resolve()),
        "knowledge_base/shared/gpu_arch_gfx942.md",
    ]


def test_codex_trio_stops_when_design_critic_rejects_final_plan(
    monkeypatch,
    tmp_path,
):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    kernel = repo / "kernel.py"
    kernel.write_text("original\n")
    responses = iter(
        [
            codex.CodexExecResult(
                final_text="CHANGE: initial",
                knowledge_reads=["knowledge_base/triton/pitfalls.md"],
            ),
            codex.CodexExecResult(final_text="VERDICT: REVISE\nBLOCKER: unsafe"),
            codex.CodexExecResult(
                final_text="CHANGE: revised",
                knowledge_reads=["knowledge_base/triton/pitfalls.md"],
            ),
            codex.CodexExecResult(final_text="VERDICT: REVISE\nBLOCKER: still unsafe"),
        ]
    )
    calls = []

    async def fake_exec(prompt, **kwargs):
        calls.append(kwargs["sandbox"])
        return next(responses)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    agent_fn = codex.make_codex_trio_agent_fn(
        Config(
            provider="codex",
            workspace=str(repo),
            knowledge_dir=_trio_test_kb(tmp_path),
        ),
        "program",
    )

    rationale = asyncio.run(agent_fn(str(kernel), "history"))

    assert "plan=REJECT no-change rounds=2" in rationale
    assert "still unsafe" in rationale
    assert calls == ["read-only"] * 4
    assert kernel.read_text() == "original\n"
    assert agent_fn.no_candidate_status == "design_rejected"
    assert agent_fn.reads_this_call == [
        str((tmp_path / "knowledge_base" / "triton" / "pitfalls.md").resolve())
    ]


def test_codex_trio_rolls_back_when_impl_critic_rejects_final_edit(
    monkeypatch,
    tmp_path,
):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    kernel = repo / "kernel.py"
    kernel.write_text("original\n")
    responses = iter(
        [
            codex.CodexExecResult(
                final_text="CHANGE: approved",
                knowledge_reads=["knowledge_base/triton/pitfalls.md"],
            ),
            codex.CodexExecResult(final_text="VERDICT: APPROVE"),
            codex.CodexExecResult(final_text="IMPLEMENTED: draft"),
            codex.CodexExecResult(final_text="VERDICT: REVISE\nBLOCKER: incorrect"),
            codex.CodexExecResult(final_text="IMPLEMENTED: attempted fix"),
            codex.CodexExecResult(final_text="VERDICT: REVISE\nBLOCKER: still incorrect"),
        ]
    )
    calls = 0

    async def fake_exec(prompt, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            kernel.write_text("draft\n")
        elif calls == 5:
            kernel.write_text("attempted fix\n")
        return next(responses)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    agent_fn = codex.make_codex_trio_agent_fn(
        Config(
            provider="codex",
            workspace=str(repo),
            knowledge_dir=_trio_test_kb(tmp_path),
        ),
        "program",
    )

    with pytest.raises(RuntimeError, match="implementation critic rejected"):
        asyncio.run(agent_fn(str(kernel), "history"))

    assert calls == 6
    assert kernel.read_text() == "original\n"
    assert agent_fn.reads_this_call == []


def test_codex_trio_rejects_out_of_target_edit_and_rolls_back(
    monkeypatch,
    tmp_path,
):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    kernel = repo / "kernel.py"
    kernel.write_text("original\n")
    sibling = repo / "other.py"
    sibling.write_text("other original\n")
    subprocess.run(["git", "add", "kernel.py", "other.py"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-m",
            "baseline",
        ],
        cwd=repo,
        capture_output=True,
        check=True,
    )
    responses = iter(
        [
            codex.CodexExecResult(
                final_text="CHANGE: grounded",
                knowledge_reads=["knowledge_base/triton/pitfalls.md"],
            ),
            codex.CodexExecResult(final_text="VERDICT: APPROVE"),
            codex.CodexExecResult(final_text="IMPLEMENTED: changed two files"),
            codex.CodexExecResult(final_text="VERDICT: APPROVE"),
        ]
    )
    calls = 0

    async def fake_exec(prompt, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            kernel.write_text("target edit\n")
            sibling.write_text("out of scope\n")
        return next(responses)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    agent_fn = codex.make_codex_trio_agent_fn(
        Config(
            provider="codex",
            workspace=str(repo),
            knowledge_dir=_trio_test_kb(tmp_path),
        ),
        "program",
    )

    with pytest.raises(RuntimeError, match="outside the target kernel"):
        asyncio.run(agent_fn(str(kernel), "history"))

    assert kernel.read_text() == "original\n"
    assert sibling.read_text() == "other original\n"
    assert subprocess.check_output(["git", "status", "--short"], cwd=repo, text=True) == ""
    assert agent_fn.reads_this_call == []


def test_codex_trio_rejects_successful_noop(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    kernel = repo / "kernel.py"
    kernel.write_text("original\n")
    subprocess.run(["git", "add", "kernel.py"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-m",
            "baseline",
        ],
        cwd=repo,
        capture_output=True,
        check=True,
    )
    responses = iter(
        [
            codex.CodexExecResult(
                final_text="CHANGE: grounded",
                knowledge_reads=["knowledge_base/triton/pitfalls.md"],
            ),
            codex.CodexExecResult(final_text="VERDICT: APPROVE"),
            codex.CodexExecResult(final_text="IMPLEMENTED: no change needed"),
            codex.CodexExecResult(final_text="VERDICT: APPROVE"),
        ]
    )

    async def fake_exec(prompt, **kwargs):
        return next(responses)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    agent_fn = codex.make_codex_trio_agent_fn(
        Config(
            provider="codex",
            workspace=str(repo),
            knowledge_dir=_trio_test_kb(tmp_path),
        ),
        "program",
    )

    with pytest.raises(RuntimeError, match="without editing the target kernel"):
        asyncio.run(agent_fn(str(kernel), "history"))

    assert kernel.read_text() == "original\n"
    assert subprocess.check_output(["git", "status", "--short"], cwd=repo, text=True) == ""
    assert agent_fn.reads_this_call == []


def test_codex_trio_restores_target_when_critic_fails(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    kernel = repo / "kernel.py"
    kernel.write_text("original\n")
    calls = 0

    async def fake_exec(prompt, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return codex.CodexExecResult(
                final_text="CHANGE: grounded",
                knowledge_reads=["knowledge_base/triton/pitfalls.md"],
            )
        if calls == 2:
            return codex.CodexExecResult(final_text="VERDICT: APPROVE")
        if calls == 3:
            kernel.write_text("partial implementation\n")
            return codex.CodexExecResult(final_text="IMPLEMENTED: partial")
        raise SDKResultError(SDKErrorKind.TRANSPORT, "critic disconnected")

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    agent_fn = codex.make_codex_trio_agent_fn(
        Config(
            provider="codex",
            workspace=str(repo),
            knowledge_dir=_trio_test_kb(tmp_path),
        ),
        "program",
    )

    with pytest.raises(SDKResultError):
        asyncio.run(agent_fn(str(kernel), "history"))

    assert kernel.read_text() == "original\n"
    assert agent_fn.reads_this_call == []


def test_direct_orchestrator_routes_end_to_end_without_restricting_tmp(
    monkeypatch,
    tmp_path,
):
    captured = {}

    async def fake_exec(prompt, **kwargs):
        captured["prompt"] = prompt
        captured["kwargs"] = kwargs
        return codex.CodexExecResult(final_text="done", completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    config = Config(
        provider="codex",
        workspace=str(tmp_path),
        gpu_target="gfx942",
        codex_model="gpt-test",
    )

    asyncio.run(
        codex.run_codex_orchestrator(
            task_yaml="task_id: x\nbackends: [triton]\ngpu_target: gfx950\n",
            config=config,
        )
    )

    assert captured["kwargs"]["cwd"] == str(tmp_path)
    assert captured["kwargs"]["model"] == "gpt-test"
    assert captured["kwargs"].get("restrict_tmp", False) is False
    assert captured["kwargs"]["sandbox"] == "workspace-write"
    assert "gpu_target: gfx942" in captured["prompt"]


def test_direct_edit_trio_runs_parallel_specialists_builder_and_reviewer(
    monkeypatch,
    tmp_path,
):
    calls = []
    specialists_active = 0
    specialists_peak = 0
    builder_started_while_specialists = False

    async def fake_exec(prompt, **kwargs):
        nonlocal builder_started_while_specialists
        nonlocal specialists_active, specialists_peak
        if "Role: Architect." in prompt:
            role = "architect"
        elif "Role: Verification Fellow." in prompt:
            role = "verification"
        elif "independent implementation Reviewer" in prompt:
            role = "reviewer"
        else:
            role = "builder"
        calls.append((role, prompt, kwargs))
        if role == "builder":
            builder_started_while_specialists = specialists_active == 2
        if role in {"architect", "verification"}:
            specialists_active += 1
            specialists_peak = max(specialists_peak, specialists_active)
            await asyncio.sleep(0)
            specialists_active -= 1
        reports = {
            "architect": "prioritize the K1/K2 boundary and measured roofline",
            "verification": "run bounds and one-GPU canary gates before TP8",
            "builder": "implemented and validated the focused change",
            "reviewer": "no blocking issue\nVERDICT: APPROVE",
        }
        return codex.CodexExecResult(
            final_text=reports[role],
            completed=True,
        )

    monkeypatch.setattr(
        codex,
        "_single_fellow_context",
        lambda *args: "BUILDER_ONLY_EXPERTISE",
    )
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    config = Config(
        provider="codex",
        workspace=str(tmp_path),
        gpu_target="gfx950",
    )

    asyncio.run(
        codex.run_codex_orchestrator(
            task_yaml="task_id: team\nbackends: [flydsl]\ngpu_target: gfx950\n",
            config=config,
            trio=True,
        )
    )

    assert specialists_peak == 2
    assert builder_started_while_specialists is True
    assert [role for role, _, _ in calls] == [
        "architect",
        "verification",
        "builder",
        "reviewer",
    ]
    assert calls[0][2]["sandbox"] == "read-only"
    assert calls[1][2]["sandbox"] == "read-only"
    assert calls[2][2]["sandbox"] == "workspace-write"
    assert calls[3][2]["sandbox"] == "read-only"
    assert "BUILDER_ONLY_EXPERTISE" not in calls[0][1]
    assert "BUILDER_ONLY_EXPERTISE" not in calls[1][1]
    assert "BUILDER_ONLY_EXPERTISE" in calls[2][1]
    assert calls[0][2]["usage_label"] == "architect"
    assert calls[1][2]["usage_label"] == "verification"
    assert calls[2][2]["usage_label"] == "builder"
    assert calls[3][2]["usage_label"] == "reviewer"
    assert "Independent Architect report" not in calls[2][1]
    assert "Independent Architect report" in calls[3][1]
    assert "one-GPU canary gates" in calls[3][1]
    status = json.loads((tmp_path / "agent_status.json").read_text())["agents"]
    assert status["architect"]["state"] == "stopped"
    assert status["verification-fellow"]["state"] == "stopped"
    assert status["builder"]["state"] == "stopped"
    assert status["reviewer"]["last_action"] == "VERDICT: APPROVE"
    assert status["orchestrator"]["stage"] == "done"


def test_direct_edit_trio_returns_reviewer_feedback_to_builder(monkeypatch, tmp_path):
    calls = []

    async def fake_exec(prompt, **kwargs):
        if "Role: Architect." in prompt:
            role, text = "architect", "architecture report"
        elif "Role: Verification Fellow." in prompt:
            role, text = "verification", "verification report"
        elif "This is the bounded revision turn." in prompt:
            role, text = "revision", "fixed bounds defect"
        elif "independent implementation Reviewer" in prompt:
            role, text = "reviewer", "fix peer extent\nVERDICT: REVISE"
        else:
            role, text = "builder", "first implementation"
        calls.append((role, prompt, kwargs))
        return codex.CodexExecResult(final_text=text, completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    result = asyncio.run(
        codex.run_codex_orchestrator(
            task_yaml="task_id: team-revise\nbackends: [flydsl]\ngpu_target: gfx950\n",
            config=Config(
                provider="codex",
                workspace=str(tmp_path),
                gpu_target="gfx950",
            ),
            trio=True,
        )
    )

    assert [role for role, _, _ in calls] == [
        "architect",
        "verification",
        "builder",
        "reviewer",
        "revision",
    ]
    assert "fix peer extent" in calls[-1][1]
    assert calls[-1][2]["sandbox"] == "workspace-write"
    assert result is None
    status = json.loads((tmp_path / "agent_status.json").read_text())["agents"]
    assert status["builder"]["last_action"] == "review fixes implemented"
    assert status["orchestrator"]["stage"] == "done"


def test_direct_edit_trio_uses_container_sandbox_for_read_only_roles(
    monkeypatch,
    tmp_path,
):
    sandboxes = []

    async def fake_exec(prompt, **kwargs):
        sandboxes.append(kwargs["sandbox"])
        verdict = (
            "VERDICT: APPROVE"
            if "independent implementation Reviewer" in prompt
            else "report"
        )
        return codex.CodexExecResult(final_text=verdict, completed=True)

    monkeypatch.setenv("KERNEL_AGENTS_CODEX_RUN_SANDBOX", "danger-full-access")
    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)

    asyncio.run(
        codex.run_codex_orchestrator(
            task_yaml="task_id: team-container\nbackends: [flydsl]\ngpu_target: gfx950\n",
            config=Config(
                provider="codex",
                workspace=str(tmp_path),
                gpu_target="gfx950",
            ),
            trio=True,
        )
    )

    assert sandboxes == [
        "danger-full-access",
        "danger-full-access",
        "danger-full-access",
        "danger-full-access",
    ]


def test_direct_orchestrator_validates_task_inputs(tmp_path):
    config = Config(provider="codex", workspace=str(tmp_path))

    with pytest.raises(SystemExit, match="Provide either"):
        asyncio.run(codex.run_codex_orchestrator(config=config))

    with pytest.raises(SystemExit, match="Task file not found"):
        asyncio.run(
            codex.run_codex_orchestrator(
                task_path=tmp_path / "missing.yaml",
                config=config,
            )
        )


def test_direct_orchestrator_reads_task_file_and_handles_missing_resume(
    monkeypatch,
    tmp_path,
    capsys,
):
    task = tmp_path / "task.yaml"
    task.write_text("task_id: from-file\nbackends: [triton]\ngpu_target: gfx942\n")
    captured = {}

    async def fake_exec(prompt, **kwargs):
        captured["prompt"] = prompt
        captured["kwargs"] = kwargs
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    config = Config(
        provider="codex",
        workspace=str(tmp_path),
        experiments_dir=tmp_path / "experiments",
        gpu_target="gfx942",
    )

    asyncio.run(
        codex.run_codex_orchestrator(
            task_path=task,
            config=config,
            experiment_id="missing-exp",
        )
    )

    assert "task_id: from-file" in captured["prompt"]
    assert captured["kwargs"]["cwd"] == str(tmp_path)
    assert "Experiment missing-exp not found" in capsys.readouterr().err


def _minimal_terminal_contract():
    return {
        "trust": "self_attested",
        "shapes": {
            "unit": {
                "max_candidate_ms": 1.0,
                "max_ratio": 0.99,
            },
        },
        "min_candidate_samples": 1,
        "min_reference_samples": 1,
        "correctness_shapes": ["unit"],
        "resource_limits": {"spills": 0},
        "required_artifacts": ["kernel"],
        "require_experiment_ids": False,
    }


def _campaign_task_yaml(
    root,
    *,
    max_rounds=3,
    review_id=None,
    terminal_evidence=None,
):
    workspace_kernel = root.parent / "workspace-kernel.py"
    if not workspace_kernel.exists():
        workspace_kernel.write_text("verified kernel\n")
    task = {
        "task_id": "campaign",
        "backends": ["flydsl"],
        "gpu_target": "gfx950",
        "paths": {"kernel": str(workspace_kernel)},
        "campaign_controller": {
            "max_rounds": max_rounds,
            "max_hours": 1,
            "round_timeout_sec": 30,
            "retry_backoff_sec": 0,
            "retry_backoff_max_sec": 0,
            "kernel_artifact": {
                "state_field": "candidate_artifact",
                "bundle_root": "bundles",
                "role": "kernel",
                "workspace_path": str(workspace_kernel),
                "workspace_mode": workspace_kernel.stat().st_mode & 0o7777,
            },
        },
        "campaign_state": {"root": str(root)},
    }
    if review_id is not None:
        task["active_subagent_review"] = {"review_id": review_id}
    task["campaign_controller"]["terminal_evidence"] = (
        terminal_evidence if terminal_evidence is not None else _minimal_terminal_contract()
    )
    return yaml.safe_dump(task, sort_keys=False)


def _publish_campaign_state(root, state, *, atomic=False):
    workspace_kernel = root.parent / "workspace-kernel.py"
    if not workspace_kernel.exists():
        workspace_kernel.write_text("verified kernel\n")
    if state.get("status") == "CONTINUE_REQUIRED":
        digest = hashlib.sha256(workspace_kernel.read_bytes()).hexdigest()
        bundled = root / "bundles" / digest / "kernel.py"
        bundled.parent.mkdir(parents=True, exist_ok=True)
        bundled.write_bytes(workspace_kernel.read_bytes())
        state = dict(state)
        state["candidate_artifact"] = {
            "role": "kernel",
            "path": f"{digest}/kernel.py",
            "sha256": digest,
        }
    elif state.get("status") == "BEAT_BASELINE" and "terminal_evidence" not in state:
        digest = hashlib.sha256(workspace_kernel.read_bytes()).hexdigest()
        bundled = root / "bundles" / digest / "kernel.py"
        bundled.parent.mkdir(parents=True, exist_ok=True)
        bundled.write_bytes(workspace_kernel.read_bytes())
        state = dict(state)
        state["terminal_evidence"] = {
            "round": state["round"],
            "shapes": {
                "unit": {
                    "candidate_samples_ms": [0.5],
                    "candidate_median_ms": 0.5,
                    "reference_samples_ms": [1.0],
                    "reference_median_ms": 1.0,
                    "ratio": 0.5,
                    "cap_ms": 1.0,
                    "ratio_cap": 0.99,
                },
            },
            "correctness": {"passed": True, "shapes": ["unit"]},
            "resources": {"passed": True, "spills": 0},
            "bundle": {
                "artifacts": {
                    "kernel": {
                        "path": f"{digest}/kernel.py",
                        "sha256": digest,
                    },
                },
            },
        }
    destination = root / "state.yaml"
    if atomic:
        replacement = root / "state.yaml.next"
        replacement.write_text(yaml.safe_dump(state))
        replacement.replace(destination)
    else:
        destination.write_text(yaml.safe_dump(state))
    return state


def _direct_config(tmp_path):
    return Config(
        provider="codex",
        workspace=str(tmp_path),
        gpu_target="gfx950",
    )


def _campaign_runtime(root):
    return (
        codex._controller_runtime_dir()
        / hashlib.sha256(str(codex._absolute_lexical_path(root)).encode()).hexdigest()
    )


def test_direct_orchestrator_allows_container_gpu_sandbox_override(
    monkeypatch,
    tmp_path,
):
    captured = {}

    async def fake_exec(prompt, **kwargs):
        captured["kwargs"] = kwargs
        return codex.CodexExecResult(final_text="done", completed=True)

    monkeypatch.setenv("KERNEL_AGENTS_CODEX_RUN_SANDBOX", "danger-full-access")
    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)

    asyncio.run(
        codex.run_codex_orchestrator(
            task_yaml="task_id: x\nbackends: [triton]\ngpu_target: gfx950\n",
            config=_direct_config(tmp_path),
        )
    )

    assert captured["kwargs"]["sandbox"] == "danger-full-access"


def test_direct_orchestrator_rejects_invalid_sandbox_override(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv("KERNEL_AGENTS_CODEX_RUN_SANDBOX", "gpu")
    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")

    with pytest.raises(ValueError, match="invalid KERNEL_AGENTS_CODEX_RUN_SANDBOX"):
        asyncio.run(
            codex.run_codex_orchestrator(
                task_yaml="task_id: x\nbackends: [triton]\ngpu_target: gfx950\n",
                config=_direct_config(tmp_path),
            )
        )


def _init_direct_patch_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.check_call(["git", "init", "-q"], cwd=repo)
    subprocess.check_call(["git", "config", "user.email", "test@example.com"], cwd=repo)
    subprocess.check_call(["git", "config", "user.name", "KernelForge Test"], cwd=repo)
    (repo / "kernel.py").write_text("VALUE = 1\n")
    (repo / "wrapper.py").write_text("WRAPPER = 1\n")
    (repo / "driver.py").write_text("DRIVER = 1\n")
    subprocess.check_call(["git", "add", "."], cwd=repo)
    subprocess.check_call(["git", "commit", "-qm", "base"], cwd=repo)
    return repo


def test_direct_patch_only_run_host_validates_committed_candidate(
    monkeypatch,
    tmp_path,
):
    repo = _init_direct_patch_repo(tmp_path)
    cache_key_file = tmp_path / "cache_key.txt"
    perf_file = tmp_path / "perf_ran.txt"
    task_yaml = f"""
task_id: direct_patch_host_validate
backends: [flydsl]
gpu_target: gfx950
paths:
  kernel: {repo / "kernel.py"}
  wrapper: {repo / "wrapper.py"}
  driver: {repo / "driver.py"}
  correctness_cmd: "python -c \\"import os, pathlib; pathlib.Path('{cache_key_file}').write_text(os.environ['KERNELFORGE_CANDIDATE_CACHE_KEY']); assert pathlib.Path('kernel.py').read_text() == 'VALUE = 2\\\\n'\\""
  performance_cmd: "python -c \\"import pathlib; pathlib.Path('{perf_file}').write_text('yes'); print('median_us: 8.0')\\""
candidate_policy:
  require_structural_rewrite: true
  small_change_max_diff_lines: 40
  min_improvement_us: 0.12
roofline:
  engineering_bound_us: 6.0
  measured_us: 8.0
  timing_domain: raw_kernel
"""
    captured = {}

    async def fake_agent(kernel_path, experiment_history):
        captured["extra"] = config.codex_patch_only_extra_files
        Path(kernel_path).write_text("VALUE = 2\n")
        (repo / "wrapper.py").write_text("WRAPPER = 2\n")
        fake_agent.last_rewrite_reason = "replace producer handoff ownership"
        return "roofline gap: reduces producer handoff bytes"

    def fake_make_agent(config_arg, *args, **kwargs):
        captured["program_md"] = kwargs["program_md"]
        kwargs["usage"].add_usage(
            {"input_tokens": 100, "cached_input_tokens": 40, "output_tokens": 20}
        )
        return fake_agent

    from kernel_agents.orchestrator import patch_only

    config = Config(
        provider="codex",
        workspace=str(repo),
        gpu_target="gfx950",
        codex_patch_only=True,
        lean_mode=True,
        experiments_dir=tmp_path / "experiments",
    )
    config.experiments_dir.mkdir(parents=True)
    (config.experiments_dir / "direct-runs.jsonl").write_text(
        json.dumps(
            {
                "task_id": "prior_scope",
                "target": f"{repo.resolve()}:different_scope:kernel.py",
                "outcome": "accepted_best_cmd_failed",
                "rationale": "vectorized the same LDS scale loads",
                "validation": {
                    "accepted_best_cmd": {
                        "returncode": 1,
                        "summary": "seq6 regressed 2.0%",
                    }
                },
            }
        )
        + "\n"
    )
    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(patch_only, "make_codex_patch_only_agent_fn", fake_make_agent)

    asyncio.run(codex.run_codex_orchestrator(task_yaml=task_yaml, config=config))

    head = subprocess.check_output(["git", "rev-parse", "--short=12", "HEAD"], cwd=repo, text=True).strip()
    assert cache_key_file.read_text() == head
    assert perf_file.read_text() == "yes"
    ledger = json.loads(
        (tmp_path / "experiments" / "direct_patch_host_validate.roofline.json").read_text()
    )
    assert ledger["measurement"]["us"] == 8.0
    assert ledger["engineering_bound_us"] == 6.0
    assert ledger["efficiency"] == 0.75
    run_record = json.loads(
        (tmp_path / "experiments" / "direct_patch_host_validate.run.json").read_text()
    )
    assert run_record["outcome"] == "retained"
    assert run_record["llm_usage"]["input_tokens"] == 100
    assert run_record["cached_input_fraction"] == 0.4
    assert run_record["roofline"]["efficiency"] == 0.75
    assert run_record["admission_status"] == "admitted"
    assert run_record["candidate_fingerprint"]
    assert run_record["changed_lines"] == 4
    assert run_record["rewrite_reason"] == "replace producer handoff ownership"
    assert run_record["target"] == f"{repo.resolve()}:kernel:kernel.py"
    history = [
        json.loads(line)
        for line in (tmp_path / "experiments" / "direct-runs.jsonl").read_text().splitlines()
    ]
    assert history[-1]["task_id"] == "direct_patch_host_validate"
    assert history[-1]["outcome"] == "retained"
    assert "wrapper.py" in captured["extra"]
    assert "driver.py" not in captured["extra"]
    assert "Architect roofline gap distribution" in captured["program_md"]
    assert "provisional roofline ratio: current 75%, gap 25%" in captured["program_md"]
    assert "credible path to at least 0.12 us latency" in captured["program_md"]
    assert "full remaining distance" in captured["program_md"]
    assert "Recent host-validated attempts on this kernel" in captured["program_md"]
    assert "vectorized the same LDS scale loads" in captured["program_md"]
    assert "seq6 regressed 2.0%" in captured["program_md"]
    assert subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True) == ""
    assert subprocess.check_output(["git", "log", "-1", "--pretty=%s"], cwd=repo, text=True).strip() == (
        "codex-run candidate: direct_patch_host_validate"
    )


def test_direct_patch_only_run_reverts_failed_candidate(
    monkeypatch,
    tmp_path,
):
    repo = _init_direct_patch_repo(tmp_path)
    task_yaml = f"""
task_id: direct_patch_failed
backends: [flydsl]
gpu_target: gfx950
paths:
  kernel: {repo / "kernel.py"}
  correctness_cmd: "python -c \\"raise SystemExit(7)\\""
"""

    async def fake_agent(kernel_path, experiment_history):
        Path(kernel_path).write_text("VALUE = 999\n")
        return "roofline gap: changes partial traffic"

    def fake_make_agent(*args, **kwargs):
        return fake_agent

    from kernel_agents.orchestrator import patch_only

    config = Config(
        provider="codex",
        workspace=str(repo),
        gpu_target="gfx950",
        codex_patch_only=True,
        lean_mode=True,
        experiments_dir=tmp_path / "experiments",
    )
    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(patch_only, "make_codex_patch_only_agent_fn", fake_make_agent)

    asyncio.run(codex.run_codex_orchestrator(task_yaml=task_yaml, config=config))

    assert (repo / "kernel.py").read_text() == "VALUE = 1\n"
    assert subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True) == ""
    assert subprocess.check_output(["git", "log", "-1", "--pretty=%s"], cwd=repo, text=True).strip() == (
        'Revert "codex-run candidate: direct_patch_failed"'
    )
    record = json.loads(
        (tmp_path / "experiments" / "direct_patch_failed.run.json").read_text()
    )
    assert record["outcome"] == "correctness_cmd_failed"
    assert record["validation"]["correctness_cmd"]["returncode"] == 7


def test_direct_patch_only_run_reverts_failed_accepted_best_gate(
    monkeypatch,
    tmp_path,
):
    repo = _init_direct_patch_repo(tmp_path)
    task_yaml = f"""
task_id: direct_patch_failed_accepted_best
backends: [flydsl]
gpu_target: gfx950
paths:
  kernel: {repo / "kernel.py"}
  correctness_cmd: 'python -c "assert True"'
  performance_cmd: 'python -c "assert True"'
  accepted_best_cmd: 'python -c "raise SystemExit(9)"'
"""

    async def fake_agent(kernel_path, experiment_history):
        Path(kernel_path).write_text("VALUE = 8\n")
        return "reduces VMEM traffic"

    def fake_make_agent(*args, **kwargs):
        return fake_agent

    from kernel_agents.orchestrator import patch_only

    config = Config(
        provider="codex",
        workspace=str(repo),
        gpu_target="gfx950",
        codex_patch_only=True,
        lean_mode=True,
        experiments_dir=tmp_path / "experiments",
    )
    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(patch_only, "make_codex_patch_only_agent_fn", fake_make_agent)

    asyncio.run(codex.run_codex_orchestrator(task_yaml=task_yaml, config=config))

    assert (repo / "kernel.py").read_text() == "VALUE = 1\n"
    assert subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True) == ""
    record = json.loads(
        (
            tmp_path
            / "experiments"
            / "direct_patch_failed_accepted_best.run.json"
        ).read_text()
    )
    assert record["outcome"] == "accepted_best_cmd_failed"
    assert record["validation"]["correctness_cmd"]["returncode"] == 0
    assert record["validation"]["performance_cmd"]["returncode"] == 0
    assert record["validation"]["accepted_best_cmd"]["returncode"] == 9


def test_direct_trio_retains_candidate_pmc_before_performance_reject(
    monkeypatch,
    tmp_path,
):
    repo = _init_direct_patch_repo(tmp_path)
    driver = repo / "driver.py"
    driver.write_text("print('driver')\n")
    subprocess.run(["git", "add", "driver.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "add driver"], cwd=repo, check=True)
    task_yaml = f"""
task_id: direct_trio_pmc_reject
operation: sparse_mla_decode_attention
backends: [flydsl]
gpu_target: gfx950
shapes:
  primary: {{seq: 6}}
paths:
  kernel: {repo / "kernel.py"}
  driver: driver.py
  correctness_cmd: 'python -c "assert True"'
  performance_cmd: 'python -c "raise SystemExit(8)"'
profiling:
  execution: harness
  counter_set: standard
  kernel_filter: target_kernel
  required: true
"""
    profile_calls = []
    captured = {}

    async def fake_profile(driver_script, **kwargs):
        profile_calls.append((driver_script, kwargs))
        return {
            "success": True,
            "compact": True,
            "n_dispatches": len(profile_calls),
            "n_kernels": 1,
            "kernels": [{"name": "target_kernel", "diagnosis": "MEMORY-BOUND"}],
            "message": "compact PMC",
        }

    async def fake_agent(kernel_path, experiment_history):
        captured["history"] = experiment_history
        Path(kernel_path).write_text("VALUE = 9\n")
        return "reduces producer VMEM roofline gap"

    def fake_make_trio(*args, **kwargs):
        return fake_agent

    from kernel_agents.mcp_server.tools import pmc

    config = Config(
        provider="codex",
        workspace=str(repo),
        gpu_target="gfx950",
        codex_patch_only=True,
        lean_mode=True,
        experiments_dir=tmp_path / "experiments",
    )
    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "make_codex_trio_agent_fn", fake_make_trio)
    monkeypatch.setattr(pmc, "profile_pmc", fake_profile)

    asyncio.run(
        codex.run_codex_orchestrator(
            task_yaml=task_yaml,
            config=config,
            trio=True,
        )
    )

    assert len(profile_calls) == 2
    assert profile_calls[0][0] == str(driver)
    assert profile_calls[0][1]["execution_mode"] == "harness"
    assert "[PROFILER EVIDENCE]" in captured["history"]
    record = json.loads(
        (tmp_path / "experiments" / "direct_trio_pmc_reject.run.json").read_text()
    )
    assert record["outcome"] == "performance_cmd_failed"
    assert record["baseline_pmc"]["n_dispatches"] == 1
    assert record["candidate_pmc"]["n_dispatches"] == 2
    assert record["candidate_pmc"]["kernels"][0]["diagnosis"] == "MEMORY-BOUND"
    assert (repo / "kernel.py").read_text() == "VALUE = 1\n"


def test_direct_trio_records_reviewed_design_rejection(monkeypatch, tmp_path):
    repo = _init_direct_patch_repo(tmp_path)
    task_yaml = f"""
task_id: direct_trio_design_rejected
backends: [flydsl]
gpu_target: gfx950
paths:
  kernel: {repo / "kernel.py"}
roofline:
  engineering_bound_us: 6.0
  measured_us: 8.0
  timing_domain: raw_kernel
"""

    async def fake_agent(kernel_path, experiment_history):
        return "reviewed proof: optimistic saving cannot close the roofline gap"

    fake_agent.no_candidate_status = "design_rejected"

    config = Config(
        provider="codex",
        workspace=str(repo),
        gpu_target="gfx950",
        codex_patch_only=True,
        lean_mode=True,
        experiments_dir=tmp_path / "experiments",
    )
    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "make_codex_trio_agent_fn", lambda *args, **kwargs: fake_agent)

    asyncio.run(
        codex.run_codex_orchestrator(task_yaml=task_yaml, config=config, trio=True)
    )

    record = json.loads(
        (
            tmp_path
            / "experiments"
            / "direct_trio_design_rejected.run.json"
        ).read_text()
    )
    assert record["outcome"] == "design_rejected"
    assert record["admission_status"] == "design_rejected"
    assert record["roofline"]["efficiency"] == 0.75


def test_direct_patch_only_run_reverts_and_records_host_timeout(
    monkeypatch,
    tmp_path,
):
    repo = _init_direct_patch_repo(tmp_path)
    task_yaml = f"""
task_id: direct_patch_timeout
backends: [flydsl]
gpu_target: gfx950
paths:
  kernel: {repo / "kernel.py"}
  correctness_cmd: 'python -c "assert True"'
"""

    async def fake_agent(kernel_path, experiment_history):
        Path(kernel_path).write_text("VALUE = 9\n")
        return "roofline gap: reduces producer traffic"

    def fake_make_agent(*args, **kwargs):
        return fake_agent

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="correctness", timeout=1)

    from kernel_agents.orchestrator import patch_only

    config = Config(
        provider="codex",
        workspace=str(repo),
        gpu_target="gfx950",
        codex_patch_only=True,
        lean_mode=True,
        experiments_dir=tmp_path / "experiments",
    )
    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(patch_only, "make_codex_patch_only_agent_fn", fake_make_agent)
    monkeypatch.setattr(codex, "_run_task_command", timeout)

    with pytest.raises(subprocess.TimeoutExpired):
        asyncio.run(codex.run_codex_orchestrator(task_yaml=task_yaml, config=config))

    assert (repo / "kernel.py").read_text() == "VALUE = 1\n"
    assert subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=repo, text=True
    ) == ""
    record = json.loads(
        (tmp_path / "experiments" / "direct_patch_timeout.run.json").read_text()
    )
    assert record["outcome"] == "host_validation_error"
    assert record["llm_usage"]["calls"] == 0


def test_direct_patch_only_run_restores_failed_patch_guard_before_validation(
    monkeypatch,
    tmp_path,
):
    repo = _init_direct_patch_repo(tmp_path)
    validation_marker = tmp_path / "validation_ran.txt"
    task_yaml = f"""
task_id: direct_patch_guard
backends: [flydsl]
gpu_target: gfx950
paths:
  kernel: {repo / "kernel.py"}
  patch_guard_cmd: "sh -c 'echo unsupported_inline_asm >&2; exit 6'"
  correctness_cmd: "touch {validation_marker}"
"""

    async def fake_agent(kernel_path, experiment_history):
        Path(kernel_path).write_text("VALUE = 2\n")
        return "reduces producer workgroups and partial traffic"

    def fake_make_agent(*args, **kwargs):
        return fake_agent

    from kernel_agents.orchestrator import patch_only

    config = Config(
        provider="codex",
        workspace=str(repo),
        gpu_target="gfx950",
        codex_patch_only=True,
        lean_mode=True,
        experiments_dir=tmp_path / "experiments",
    )
    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(patch_only, "make_codex_patch_only_agent_fn", fake_make_agent)

    with pytest.raises(RuntimeError, match="restored before GPU validation"):
        asyncio.run(codex.run_codex_orchestrator(task_yaml=task_yaml, config=config))

    assert (repo / "kernel.py").read_text() == "VALUE = 1\n"
    assert not validation_marker.exists()
    assert subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True) == ""
    record = json.loads(
        (tmp_path / "experiments" / "direct_patch_guard.run.json").read_text()
    )
    assert record["validation"]["patch_guard"]["returncode"] == 6
    assert "unsupported_inline_asm" in record["validation"]["patch_guard"]["summary"]
    history = codex._direct_history_context([record])
    assert "unsupported_inline_asm" in history


def test_direct_patch_only_run_rejects_non_roofline_candidate(
    monkeypatch,
    tmp_path,
):
    repo = _init_direct_patch_repo(tmp_path)
    task_yaml = f"""
task_id: direct_patch_roofline_gate
backends: [flydsl]
gpu_target: gfx950
paths:
  kernel: {repo / "kernel.py"}
  correctness_cmd: "python -c \\"raise SystemExit('should not run')\\""
"""

    async def fake_agent(kernel_path, experiment_history):
        Path(kernel_path).write_text("VALUE = 3\n")
        return "changed tile order"

    def fake_make_agent(*args, **kwargs):
        return fake_agent

    from kernel_agents.orchestrator import patch_only

    config = Config(
        provider="codex",
        workspace=str(repo),
        gpu_target="gfx950",
        codex_patch_only=True,
        lean_mode=True,
        experiments_dir=tmp_path / "experiments",
    )
    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(patch_only, "make_codex_patch_only_agent_fn", fake_make_agent)

    with pytest.raises(RuntimeError, match="roofline-centered"):
        asyncio.run(codex.run_codex_orchestrator(task_yaml=task_yaml, config=config))

    assert (repo / "kernel.py").read_text() == "VALUE = 1\n"
    assert subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True) == ""
    assert subprocess.check_output(["git", "log", "-1", "--pretty=%s"], cwd=repo, text=True).strip() == "base"
    run_record = json.loads(
        (tmp_path / "experiments" / "direct_patch_roofline_gate.run.json").read_text()
    )
    candidate_patch = Path(run_record["candidate_patch_path"])
    assert candidate_patch.is_file()
    assert "+VALUE = 3" in candidate_patch.read_text()


def test_direct_patch_only_run_accepts_roofline_gap_candidate(
    monkeypatch,
    tmp_path,
):
    repo = _init_direct_patch_repo(tmp_path)
    task_yaml = f"""
task_id: direct_patch_roofline_keep
backends: [flydsl]
gpu_target: gfx950
roofline_gap_contract:
  rule: candidate must target a measured roofline gap
paths:
  kernel: {repo / "kernel.py"}
  correctness_cmd: "python -c \\"assert True\\""
"""

    async def fake_agent(kernel_path, experiment_history):
        Path(kernel_path).write_text("VALUE = 4\n")
        return "roofline gap: reduces producer partial handoff bytes"

    def fake_make_agent(*args, **kwargs):
        return fake_agent

    from kernel_agents.orchestrator import patch_only

    config = Config(
        provider="codex",
        workspace=str(repo),
        gpu_target="gfx950",
        codex_patch_only=True,
        lean_mode=True,
        experiments_dir=tmp_path / "experiments",
    )
    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(patch_only, "make_codex_patch_only_agent_fn", fake_make_agent)

    asyncio.run(codex.run_codex_orchestrator(task_yaml=task_yaml, config=config))

    assert (repo / "kernel.py").read_text() == "VALUE = 4\n"
    assert subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True) == ""
    assert subprocess.check_output(["git", "log", "-1", "--pretty=%s"], cwd=repo, text=True).strip() == (
        "codex-run candidate: direct_patch_roofline_keep"
    )


def test_roofline_rationale_accepts_past_tense_measurable_action():
    assert codex._roofline_gap_rationale_ok(
        "Preserves producer occupancy while halved partial-record traffic"
    )


def test_roofline_rationale_accepts_reducing_lds_traffic():
    assert codex._roofline_gap_rationale_ok(
        "One vector load is reducing LDS instruction traffic."
    )


def test_roofline_rationale_accepts_corrective_lds_action():
    assert codex._roofline_gap_rationale_ok(
        "Correcting the LDS pitch prevents adjacent-row overwrite."
    )


def test_roofline_rationale_accepts_plural_mfmas():
    assert codex._roofline_gap_rationale_ok(
        "Removing runtime guards keeps QK and PV MFMAs on the critical path."
    )


def test_roofline_rationale_accepts_replacing_poll_traffic():
    assert codex._roofline_gap_rationale_ok(
        "Replaces atomic polling traffic with agent-scope acquire loads."
    )


def test_roofline_rationale_accepts_tiled_handoff_critical_path():
    assert codex._roofline_gap_rationale_ok(
        "This losslessly tiles the BF16 handoff so split loads access adjacent "
        "records, directly attacking the measured HBM/TCC-miss critical path."
    )


def test_roofline_rationale_accepts_grid_scheduling_for_cache_reuse():
    assert codex._roofline_gap_rationale_ok(
        "Compile split-major scheduling only for grids spanning two CU cohorts "
        "to expose cross-row KV reuse without perturbing smaller token-major schedules."
    )


def test_roofline_rationale_accepts_attack_on_kv_traffic():
    assert codex._roofline_gap_rationale_ok(
        "Compile-time split-major scheduling attacks cross-row KV traffic only once "
        "the producer grid spans two full CU cohorts."
    )


def test_roofline_rationale_accepts_targeting_cache_stalls():
    assert codex._roofline_gap_rationale_ok(
        "Marking one-use KV loads non-temporal targets producer cache-allocation stalls."
    )


def test_direct_patch_only_run_accepts_measurable_roofline_action(
    monkeypatch,
    tmp_path,
):
    repo = _init_direct_patch_repo(tmp_path)
    task_yaml = f"""
task_id: direct_patch_roofline_action_keep
backends: [flydsl]
gpu_target: gfx950
paths:
  kernel: {repo / "kernel.py"}
  correctness_cmd: "python -c \\"assert True\\""
"""

    async def fake_agent(kernel_path, experiment_history):
        Path(kernel_path).write_text("VALUE = 5\n")
        return "shortening the producer-to-PV synchronization critical path"

    def fake_make_agent(*args, **kwargs):
        return fake_agent

    from kernel_agents.orchestrator import patch_only

    config = Config(
        provider="codex",
        workspace=str(repo),
        gpu_target="gfx950",
        codex_patch_only=True,
        lean_mode=True,
        experiments_dir=tmp_path / "experiments",
    )
    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(patch_only, "make_codex_patch_only_agent_fn", fake_make_agent)

    asyncio.run(codex.run_codex_orchestrator(task_yaml=task_yaml, config=config))

    assert (repo / "kernel.py").read_text() == "VALUE = 5\n"
    assert subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True) == ""


def test_direct_patch_only_run_accepts_reduction_ratio_rationale(
    monkeypatch,
    tmp_path,
):
    repo = _init_direct_patch_repo(tmp_path)
    task_yaml = f"""
task_id: direct_patch_roofline_ratio_keep
backends: [flydsl]
gpu_target: gfx950
paths:
  kernel: {repo / "kernel.py"}
  correctness_cmd: "python -c \\"assert True\\""
"""

    async def fake_agent(kernel_path, experiment_history):
        Path(kernel_path).write_text("VALUE = 6\n")
        return "halves partial records, BF16/LSE handoff traffic, and reducer work"

    def fake_make_agent(*args, **kwargs):
        return fake_agent

    from kernel_agents.orchestrator import patch_only

    config = Config(
        provider="codex",
        workspace=str(repo),
        gpu_target="gfx950",
        codex_patch_only=True,
        lean_mode=True,
        experiments_dir=tmp_path / "experiments",
    )
    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(patch_only, "make_codex_patch_only_agent_fn", fake_make_agent)

    asyncio.run(codex.run_codex_orchestrator(task_yaml=task_yaml, config=config))

    assert (repo / "kernel.py").read_text() == "VALUE = 6\n"
    assert subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True) == ""


def test_direct_patch_only_run_accepts_occupancy_latency_rationale(
    monkeypatch,
    tmp_path,
):
    repo = _init_direct_patch_repo(tmp_path)
    task_yaml = f"""
task_id: direct_patch_roofline_occupancy_keep
backends: [flydsl]
gpu_target: gfx950
paths:
  kernel: {repo / "kernel.py"}
  correctness_cmd: 'python -c "assert True"'
"""

    async def fake_agent(kernel_path, experiment_history):
        Path(kernel_path).write_text("VALUE = 7\n")
        return "raise resident waves to hide dominant VMEM latency"

    def fake_make_agent(*args, **kwargs):
        return fake_agent

    from kernel_agents.orchestrator import patch_only

    config = Config(
        provider="codex",
        workspace=str(repo),
        gpu_target="gfx950",
        codex_patch_only=True,
        lean_mode=True,
        experiments_dir=tmp_path / "experiments",
    )
    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(patch_only, "make_codex_patch_only_agent_fn", fake_make_agent)

    asyncio.run(codex.run_codex_orchestrator(task_yaml=task_yaml, config=config))

    assert (repo / "kernel.py").read_text() == "VALUE = 7\n"
    assert subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True) == ""


def test_direct_orchestrator_campaign_relaunches_until_beat(
    monkeypatch,
    tmp_path,
):
    root = tmp_path / "campaign"
    root.mkdir()
    _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 8,
            "next_experiment": "plan-a",
        },
    )
    prompts = []
    timeouts = []
    additional_dirs = []

    async def fake_exec(prompt, **kwargs):
        prompts.append(prompt)
        timeouts.append(kwargs["timeout_sec"])
        additional_dirs.append(kwargs["additional_dirs"])
        if len(prompts) == 1:
            _publish_campaign_state(
                root,
                {
                    "status": "CONTINUE_REQUIRED",
                    "round": 9,
                    "next_experiment": "plan-b",
                },
            )
        else:
            _publish_campaign_state(
                root,
                {
                    "status": "BEAT_BASELINE",
                    "round": 10,
                    "next_experiment": "plan-b",
                },
            )
        return codex.CodexExecResult(final_text="round done", completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)

    asyncio.run(
        codex.run_codex_orchestrator(
            task_yaml=_campaign_task_yaml(root),
            config=_direct_config(tmp_path),
        )
    )

    assert len(prompts) == 2
    assert timeouts == [30, 30]
    assert "Controller invocation round: 1/3" in prompts[0]
    assert "Active next_experiment:\nplan-a" in prompts[0]
    assert "Controller invocation round: 2/3" in prompts[1]
    assert "Active next_experiment:\nplan-b" in prompts[1]
    assert additional_dirs == [[str(root.resolve())], [str(root.resolve())]]
    runtime = _campaign_runtime(root)
    manifest = json.loads((runtime / "round-000009-continue_required.json").read_text())
    assert manifest["workspace_path"] == str((tmp_path / "workspace-kernel.py").resolve())
    assert manifest["evidence_trust"] == "self_attested"
    assert "does not independently prove" in manifest["trust_scope"]
    assert "self-attested terminal state evidence" in prompts[0]


@pytest.mark.parametrize(
    "state_review",
    [None, "review-old"],
    ids=["missing", "stale"],
)
def test_campaign_rejects_missing_or_stale_active_review_before_launch(
    monkeypatch,
    tmp_path,
    state_review,
):
    root = tmp_path / "campaign"
    root.mkdir()
    state = {
        "status": "CONTINUE_REQUIRED",
        "round": 4,
        "next_experiment": "stale-plan",
    }
    if state_review is not None:
        state["active_review_id"] = state_review
    _publish_campaign_state(root, state)
    launched = False

    async def fake_exec(prompt, **kwargs):
        nonlocal launched
        launched = True
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)

    with pytest.raises(RuntimeError, match="stale campaign plan"):
        asyncio.run(
            codex.run_codex_orchestrator(
                task_yaml=_campaign_task_yaml(root, review_id="review-current"),
                config=_direct_config(tmp_path),
            )
        )

    assert launched is False


def test_campaign_recovers_retryable_failure_after_atomic_state_advance(
    monkeypatch,
    tmp_path,
    capsys,
):
    root = tmp_path / "campaign"
    root.mkdir()
    _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 11,
            "active_review_id": "review-current",
            "next_experiment": "plan-a",
        },
    )
    prompts = []

    def publish(state):
        _publish_campaign_state(root, state, atomic=True)

    async def fake_exec(prompt, **kwargs):
        prompts.append(prompt)
        if len(prompts) == 1:
            publish(
                {
                    "status": "CONTINUE_REQUIRED",
                    "round": 12,
                    "active_review_id": "review-current",
                    "next_experiment": "plan-b",
                }
            )
            raise SDKResultError(
                SDKErrorKind.TRANSPORT,
                "terminal turn.completed event was lost",
            )
        publish(
            {
                "status": "BEAT_BASELINE",
                "round": 13,
                "active_review_id": "review-current",
                "next_experiment": "plan-b",
            }
        )
        return codex.CodexExecResult(final_text="target reached", completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)

    asyncio.run(
        codex.run_codex_orchestrator(
            task_yaml=_campaign_task_yaml(root, review_id="review-current"),
            config=_direct_config(tmp_path),
        )
    )

    assert len(prompts) == 2
    assert "Active next_experiment:\nplan-a" in prompts[0]
    assert "Active next_experiment:\nplan-b" in prompts[1]
    assert (
        "retryable transport failure after publishing a valid next_experiment"
        in capsys.readouterr().out
    )


def test_campaign_retries_then_raises_retryable_failure_without_state_advance(
    monkeypatch,
    tmp_path,
):
    root = tmp_path / "campaign"
    root.mkdir()
    _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 1,
            "next_experiment": "repeat-me",
        },
    )
    calls = 0

    async def fake_exec(prompt, **kwargs):
        nonlocal calls
        calls += 1
        (tmp_path / "workspace-kernel.py").write_text(f"failed retry mutation {calls}\n")
        raise SDKResultError(SDKErrorKind.TRANSPORT, "connection lost")

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)

    with pytest.raises(SDKResultError, match="connection lost"):
        asyncio.run(
            codex.run_codex_orchestrator(
                task_yaml=_campaign_task_yaml(root),
                config=_direct_config(tmp_path),
            )
        )
    assert calls == 3
    assert (tmp_path / "workspace-kernel.py").read_text() == "verified kernel\n"


def test_campaign_lock_rejects_concurrent_controller(tmp_path):
    first = codex._acquire_codex_campaign_lock(tmp_path)
    try:
        with pytest.raises(RuntimeError, match="another Codex campaign controller"):
            codex._acquire_codex_campaign_lock(tmp_path)
    finally:
        first.close()


def test_campaign_clean_reentry_skips_codex(monkeypatch, tmp_path, capsys):
    root = tmp_path / "campaign"
    root.mkdir()
    _campaign_task_yaml(root)
    _publish_campaign_state(root, {"status": "BEAT_BASELINE", "round": 9})
    launched = False

    async def fake_exec(prompt, **kwargs):
        nonlocal launched
        launched = True
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)

    asyncio.run(
        codex.run_codex_orchestrator(
            task_yaml=_campaign_task_yaml(root),
            config=_direct_config(tmp_path),
        )
    )

    assert launched is False
    assert "already BEAT_BASELINE; no Codex round needed" in capsys.readouterr().out


@pytest.mark.parametrize(
    "task",
    [
        {"campaign_controller": {}},
        {"campaign_state": {"root": "/tmp/state"}},
        {"campaign_controller": {}, "campaign_state": None},
        {"campaign_controller": None, "campaign_state": {"root": "/tmp/state"}},
    ],
)
def test_campaign_configuration_fails_closed_on_partial_or_invalid_sections(task):
    with pytest.raises(ValueError, match="campaign_"):
        codex._codex_campaign_config(task)


@pytest.mark.parametrize(
    "field",
    [
        "max_rounds",
        "round_timeout_sec",
        "retry_max_attempts",
        "terminal_evidence.min_candidate_samples",
        "terminal_evidence.min_reference_samples",
    ],
)
@pytest.mark.parametrize("value", [True, 1.5, "3"])
def test_campaign_configuration_rejects_coerced_integers(tmp_path, field, value):
    root = tmp_path / "campaign"
    root.mkdir()
    task = yaml.safe_load(_campaign_task_yaml(root))
    controller = task["campaign_controller"]
    if field.startswith("terminal_evidence."):
        controller["terminal_evidence"][field.rsplit(".", 1)[1]] = value
    else:
        controller[field] = value

    with pytest.raises(ValueError, match="must be an integer"):
        codex._codex_campaign_config(task, workspace=str(tmp_path))


def test_campaign_configuration_canonicalizes_root(tmp_path):
    root = tmp_path / "campaign"
    root.mkdir()
    task = yaml.safe_load(_campaign_task_yaml(root))
    task["campaign_state"]["root"] = str(root / ".." / root.name)

    campaign = codex._codex_campaign_config(task, workspace=str(tmp_path))

    assert campaign is not None
    assert campaign.root == root.resolve()
    assert campaign.state_path == root.resolve() / "state.yaml"
    assert campaign.kernel_artifact.bundle_root == root.resolve() / "bundles"


def test_campaign_configuration_binds_declared_source_to_task_kernel(tmp_path):
    root = tmp_path / "campaign"
    root.mkdir()
    task = yaml.safe_load(_campaign_task_yaml(root))
    other = tmp_path / "other-kernel.py"
    other.write_text("other\n")
    task["paths"]["kernel"] = str(other)

    with pytest.raises(
        ValueError,
        match="workspace_path must exactly match paths.kernel",
    ):
        codex._codex_campaign_config(task, workspace=str(tmp_path))


def test_campaign_rejects_wrong_declared_initial_workspace_mode(
    monkeypatch,
    tmp_path,
):
    root = tmp_path / "campaign"
    root.mkdir()
    task = yaml.safe_load(_campaign_task_yaml(root))
    task["campaign_controller"]["kernel_artifact"]["workspace_mode"] = 0o600
    _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 1,
            "next_experiment": "plan-a",
        },
    )
    launched = False

    async def fake_exec(prompt, **kwargs):
        nonlocal launched
        launched = True
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)

    with pytest.raises(RuntimeError, match="pre-campaign workspace kernel mode"):
        asyncio.run(
            codex.run_codex_orchestrator(
                task_yaml=yaml.safe_dump(task),
                config=_direct_config(tmp_path),
            )
        )
    assert launched is False


@pytest.mark.parametrize("terminal_value", [None, {"enabled": False}])
def test_campaign_configuration_requires_enabled_terminal_evidence(
    tmp_path,
    terminal_value,
):
    root = tmp_path / "campaign"
    root.mkdir()
    task = yaml.safe_load(_campaign_task_yaml(root))
    if terminal_value is None:
        del task["campaign_controller"]["terminal_evidence"]
    else:
        task["campaign_controller"]["terminal_evidence"] = terminal_value

    with pytest.raises(ValueError, match="terminal_evidence must be enabled"):
        codex._codex_campaign_config(task, workspace=str(tmp_path))


@pytest.mark.parametrize("trust", [None, "controller_verified"])
def test_campaign_terminal_state_evidence_requires_self_attested_trust(
    tmp_path,
    trust,
):
    root = tmp_path / "campaign"
    root.mkdir()
    task = yaml.safe_load(_campaign_task_yaml(root))
    terminal = task["campaign_controller"]["terminal_evidence"]
    if trust is None:
        del terminal["trust"]
    else:
        terminal["trust"] = trust

    with pytest.raises(ValueError, match="trust must explicitly be 'self_attested'"):
        codex._codex_campaign_config(task, workspace=str(tmp_path))


def test_campaign_pairwise_gate_requires_explicit_waiver(tmp_path):
    root = tmp_path / "campaign"
    root.mkdir()
    task = yaml.safe_load(_campaign_task_yaml(root))
    terminal = task["campaign_controller"]["terminal_evidence"]
    terminal["require_pairwise_ratio"] = False

    with pytest.raises(ValueError, match="pairwise_ratio_waiver must explain"):
        codex._codex_campaign_config(task, workspace=str(tmp_path))

    terminal["pairwise_ratio_waiver"] = "reference samples are not process-aligned in this harness"
    campaign = codex._codex_campaign_config(task, workspace=str(tmp_path))
    assert campaign is not None
    assert campaign.terminal_evidence.require_pairwise_ratio is False


def test_campaign_retry_uses_bounded_exponential_backoff(
    monkeypatch,
    tmp_path,
):
    root = tmp_path / "campaign"
    root.mkdir()
    _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 1,
            "next_experiment": "plan-a",
        },
    )
    task = yaml.safe_load(_campaign_task_yaml(root, max_rounds=1))
    controller = task["campaign_controller"]
    controller["retry_max_attempts"] = 3
    controller["retry_backoff_sec"] = 0.25
    controller["retry_backoff_max_sec"] = 0.5
    calls = 0
    delays = []
    workspace_inputs = []

    async def fake_sleep(delay):
        delays.append(delay)

    async def fake_exec(prompt, **kwargs):
        nonlocal calls
        calls += 1
        workspace_inputs.append((tmp_path / "workspace-kernel.py").read_text())
        if calls <= 3:
            (tmp_path / "workspace-kernel.py").write_text(f"partial mutation {calls}\n")
            raise SDKResultError(SDKErrorKind.TRANSPORT, "temporary disconnect")
        _publish_campaign_state(
            root,
            {"status": "BEAT_BASELINE", "round": 2},
        )
        return codex.CodexExecResult(final_text="done", completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    monkeypatch.setattr(codex.asyncio, "sleep", fake_sleep)

    asyncio.run(
        codex.run_codex_orchestrator(
            task_yaml=yaml.safe_dump(task),
            config=_direct_config(tmp_path),
        )
    )

    assert calls == 4
    assert delays == [0.25, 0.5, 0.5]
    assert workspace_inputs == ["verified kernel\n"] * 4


def test_campaign_rejects_missing_candidate_before_first_launch(
    monkeypatch,
    tmp_path,
):
    root = tmp_path / "campaign"
    root.mkdir()
    (root / "state.yaml").write_text(
        "status: CONTINUE_REQUIRED\nround: 1\nnext_experiment: plan-a\n"
    )
    launched = False

    async def fake_exec(prompt, **kwargs):
        nonlocal launched
        launched = True
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)

    with pytest.raises(RuntimeError, match="candidate_artifact.*must be a mapping"):
        asyncio.run(
            codex.run_codex_orchestrator(
                task_yaml=_campaign_task_yaml(root),
                config=_direct_config(tmp_path),
            )
        )
    assert launched is False


def test_campaign_requires_seeded_state_before_launch(monkeypatch, tmp_path):
    root = tmp_path / "campaign"
    root.mkdir()
    launched = False

    async def fake_exec(prompt, **kwargs):
        nonlocal launched
        launched = True
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)

    with pytest.raises(RuntimeError, match="requires a seeded state.yaml"):
        asyncio.run(
            codex.run_codex_orchestrator(
                task_yaml=_campaign_task_yaml(root),
                config=_direct_config(tmp_path),
            )
        )
    assert launched is False


def test_campaign_seed_requires_controller_selected_experiment(
    monkeypatch,
    tmp_path,
):
    root = tmp_path / "campaign"
    root.mkdir()
    _publish_campaign_state(
        root,
        {"status": "CONTINUE_REQUIRED", "round": 0},
    )
    launched = False

    async def fake_exec(prompt, **kwargs):
        nonlocal launched
        launched = True
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)

    with pytest.raises(RuntimeError, match="missing next_experiment"):
        asyncio.run(
            codex.run_codex_orchestrator(
                task_yaml=_campaign_task_yaml(root),
                config=_direct_config(tmp_path),
            )
        )
    assert launched is False


def test_campaign_reentry_restores_seeded_candidate_before_launch(
    monkeypatch,
    tmp_path,
):
    root = tmp_path / "campaign"
    root.mkdir()
    task_yaml = _campaign_task_yaml(root)
    _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 4,
            "next_experiment": "resume-plan",
        },
    )
    (tmp_path / "workspace-kernel.py").write_text("crash-partial mutation\n")
    observed = []

    async def fake_exec(prompt, **kwargs):
        observed.append((tmp_path / "workspace-kernel.py").read_text())
        _publish_campaign_state(
            root,
            {"status": "BEAT_BASELINE", "round": 5},
        )
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)

    asyncio.run(
        codex.run_codex_orchestrator(
            task_yaml=task_yaml,
            config=_direct_config(tmp_path),
        )
    )

    assert observed == ["verified kernel\n"]


def test_campaign_rejects_candidate_not_promoted_to_workspace(
    monkeypatch,
    tmp_path,
):
    root = tmp_path / "campaign"
    root.mkdir()
    _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 1,
            "next_experiment": "plan-a",
        },
    )

    async def fake_exec(prompt, **kwargs):
        _publish_campaign_state(
            root,
            {
                "status": "CONTINUE_REQUIRED",
                "round": 2,
                "next_experiment": "plan-b",
            },
        )
        (tmp_path / "workspace-kernel.py").write_text("unpromoted edit\n")
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)

    with pytest.raises(RuntimeError, match="does not match active workspace kernel"):
        asyncio.run(
            codex.run_codex_orchestrator(
                task_yaml=_campaign_task_yaml(root),
                config=_direct_config(tmp_path),
            )
        )
    assert (tmp_path / "workspace-kernel.py").read_text() == "verified kernel\n"


def test_campaign_budget_survives_command_reentry(monkeypatch, tmp_path):
    root = tmp_path / "campaign"
    root.mkdir()
    task_yaml = _campaign_task_yaml(root, max_rounds=1)
    _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 1,
            "next_experiment": "plan-a",
        },
    )
    calls = 0

    async def fake_exec(prompt, **kwargs):
        nonlocal calls
        calls += 1
        _publish_campaign_state(
            root,
            {
                "status": "CONTINUE_REQUIRED",
                "round": 2,
                "next_experiment": "plan-b",
            },
        )
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    config = _direct_config(tmp_path)

    asyncio.run(
        codex.run_codex_orchestrator(
            task_yaml=task_yaml,
            config=config,
        )
    )
    asyncio.run(
        codex.run_codex_orchestrator(
            task_yaml=task_yaml,
            config=config,
        )
    )

    assert calls == 1


def test_campaign_reentry_restores_deleted_workspace_from_controller_cas(
    monkeypatch,
    tmp_path,
):
    root = tmp_path / "campaign"
    root.mkdir()
    task = yaml.safe_load(_campaign_task_yaml(root, max_rounds=1))
    task["campaign_controller"]["kernel_artifact"]["workspace_mode"] = 0o640
    workspace_kernel = tmp_path / "workspace-kernel.py"
    workspace_kernel.chmod(0o640)
    task_yaml = yaml.safe_dump(task, sort_keys=False)
    _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 1,
            "next_experiment": "plan-a",
        },
    )
    calls = 0

    async def fake_exec(prompt, **kwargs):
        nonlocal calls
        calls += 1
        workspace_kernel.write_text("accepted candidate two\n")
        _publish_campaign_state(
            root,
            {
                "status": "CONTINUE_REQUIRED",
                "round": 2,
                "next_experiment": "plan-b",
            },
        )
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    config = _direct_config(tmp_path)

    asyncio.run(
        codex.run_codex_orchestrator(
            task_yaml=task_yaml,
            config=config,
        )
    )

    state = yaml.safe_load((root / "state.yaml").read_text())
    bundled = root / "bundles" / state["candidate_artifact"]["path"]
    bundled.unlink()
    workspace_kernel.unlink()
    runtime = _campaign_runtime(root)
    active = json.loads((runtime / "active-candidate.json").read_text())
    cas_path = runtime / active["cas_name"]
    assert cas_path.is_file()
    assert not cas_path.is_relative_to(root)

    asyncio.run(
        codex.run_codex_orchestrator(
            task_yaml=task_yaml,
            config=config,
        )
    )

    assert calls == 1
    assert workspace_kernel.read_text() == "accepted candidate two\n"
    assert workspace_kernel.stat().st_mode & 0o7777 == 0o640


def test_controller_cas_digest_failure_precedes_workspace_replace(tmp_path):
    root = tmp_path / "campaign"
    root.mkdir()
    task = yaml.safe_load(_campaign_task_yaml(root))
    campaign = codex._codex_campaign_config(task, workspace=str(tmp_path))
    assert campaign is not None
    state = _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 1,
            "next_experiment": "plan-a",
        },
    )
    verified = codex._validate_codex_campaign_state_contract(
        campaign,
        state,
        previous_state=None,
    )
    assert verified is not None
    lock = codex._acquire_codex_campaign_lock(root)
    workspace_kernel = tmp_path / "workspace-kernel.py"
    try:
        promoted = codex._promote_codex_candidate_to_cas(
            lock,
            campaign,
            verified,
        )
        assert promoted.cas_name is not None
        (lock.runtime_dir / promoted.cas_name).write_text("corrupt CAS bytes\n")
        workspace_kernel.write_text("workspace must survive\n")

        with pytest.raises(RuntimeError, match="digest changed before workspace"):
            codex._restore_codex_workspace_candidate(
                lock,
                campaign,
                promoted,
            )
    finally:
        lock.close()

    assert workspace_kernel.read_text() == "workspace must survive\n"
    assert not list(tmp_path.glob(".workspace-kernel.py.codex-restore-*"))


def test_active_candidate_write_failure_restores_previous_accepted_cas(
    monkeypatch,
    tmp_path,
):
    root = tmp_path / "campaign"
    root.mkdir()
    _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 1,
            "next_experiment": "plan-a",
        },
    )
    workspace_kernel = tmp_path / "workspace-kernel.py"
    writes = 0
    original_write = codex._write_codex_active_candidate

    def fail_second_active_write(*args, **kwargs):
        nonlocal writes
        writes += 1
        if writes == 2:
            raise RuntimeError("injected active-candidate write failure")
        return original_write(*args, **kwargs)

    async def fake_exec(prompt, **kwargs):
        workspace_kernel.write_text("unaccepted candidate two\n")
        _publish_campaign_state(
            root,
            {
                "status": "CONTINUE_REQUIRED",
                "round": 2,
                "next_experiment": "plan-b",
            },
        )
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(
        codex,
        "_write_codex_active_candidate",
        fail_second_active_write,
    )
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)

    with pytest.raises(RuntimeError, match="injected active-candidate"):
        asyncio.run(
            codex.run_codex_orchestrator(
                task_yaml=_campaign_task_yaml(root),
                config=_direct_config(tmp_path),
            )
        )

    assert writes == 2
    assert workspace_kernel.read_text() == "verified kernel\n"
    active = json.loads((_campaign_runtime(root) / "active-candidate.json").read_text())
    assert active["sha256"] == hashlib.sha256(b"verified kernel\n").hexdigest()


def test_post_publication_error_restores_new_durable_active_candidate(
    monkeypatch,
    tmp_path,
):
    root = tmp_path / "campaign"
    root.mkdir()
    _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 1,
            "next_experiment": "plan-a",
        },
    )
    workspace_kernel = tmp_path / "workspace-kernel.py"
    writes = 0
    recovery_loads = 0
    original_write = codex._write_codex_active_candidate
    original_recovery_load = codex._load_codex_recovery_candidate

    def publish_then_fail_second_write(*args, **kwargs):
        nonlocal writes
        writes += 1
        result = original_write(*args, **kwargs)
        if writes == 2:
            raise OSError("injected directory fsync failure after publication")
        return result

    def fail_redundant_recovery_load(*args, **kwargs):
        nonlocal recovery_loads
        recovery_loads += 1
        if recovery_loads > 1:
            raise OSError("injected recovery reload failure")
        return original_recovery_load(*args, **kwargs)

    async def fake_exec(prompt, **kwargs):
        workspace_kernel.write_text("durably accepted candidate two\n")
        _publish_campaign_state(
            root,
            {
                "status": "CONTINUE_REQUIRED",
                "round": 2,
                "next_experiment": "plan-b",
            },
        )
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(
        codex,
        "_write_codex_active_candidate",
        publish_then_fail_second_write,
    )
    monkeypatch.setattr(
        codex,
        "_load_codex_recovery_candidate",
        fail_redundant_recovery_load,
    )
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)

    with pytest.raises(OSError, match="after publication"):
        asyncio.run(
            codex.run_codex_orchestrator(
                task_yaml=_campaign_task_yaml(root),
                config=_direct_config(tmp_path),
            )
        )

    assert writes == 2
    assert recovery_loads == 1
    assert workspace_kernel.read_text() == "durably accepted candidate two\n"
    active = json.loads((_campaign_runtime(root) / "active-candidate.json").read_text())
    assert active["round"] == 2
    assert active["sha256"] == hashlib.sha256(b"durably accepted candidate two\n").hexdigest()


def test_clean_terminal_reentry_restores_terminal_cas_without_bundle(
    monkeypatch,
    tmp_path,
):
    root = tmp_path / "campaign"
    root.mkdir()
    task_yaml = _campaign_task_yaml(
        root,
        terminal_evidence=_strict_terminal_contract(),
    )
    state = _verified_terminal_state(root)
    (root / "state.yaml").write_text(yaml.safe_dump(state))
    launched = False

    async def fake_exec(prompt, **kwargs):
        nonlocal launched
        launched = True
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    config = _direct_config(tmp_path)

    asyncio.run(
        codex.run_codex_orchestrator(
            task_yaml=task_yaml,
            config=config,
        )
    )
    artifacts = state["terminal_evidence"]["bundle"]["artifacts"]
    for artifact in artifacts.values():
        (root / "bundles" / artifact["path"]).unlink()
    workspace_kernel = tmp_path / "workspace-kernel.py"
    workspace_kernel.unlink()
    active = json.loads((_campaign_runtime(root) / "active-candidate.json").read_text())
    assert [item["role"] for item in active["terminal_artifacts"]] == ["validation_report"]
    assert (_campaign_runtime(root) / active["terminal_artifacts"][0]["cas_name"]).is_file()

    asyncio.run(
        codex.run_codex_orchestrator(
            task_yaml=task_yaml,
            config=config,
        )
    )

    assert launched is False
    assert workspace_kernel.read_text() == "verified kernel\n"


def test_clean_terminal_reentry_rehashes_non_source_controller_cas(
    monkeypatch,
    tmp_path,
):
    root = tmp_path / "campaign"
    root.mkdir()
    task_yaml = _campaign_task_yaml(
        root,
        terminal_evidence=_strict_terminal_contract(),
    )
    (root / "state.yaml").write_text(yaml.safe_dump(_verified_terminal_state(root)))

    async def fake_exec(prompt, **kwargs):
        raise AssertionError("terminal campaign must not launch Codex")

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    config = _direct_config(tmp_path)
    asyncio.run(
        codex.run_codex_orchestrator(
            task_yaml=task_yaml,
            config=config,
        )
    )

    runtime = _campaign_runtime(root)
    active = json.loads((runtime / "active-candidate.json").read_text())
    evidence_cas = runtime / active["terminal_artifacts"][0]["cas_name"]
    evidence_cas.write_text("corrupt controller evidence CAS\n")
    workspace_kernel = tmp_path / "workspace-kernel.py"
    workspace_kernel.unlink()

    with pytest.raises(RuntimeError, match="does not match its pinned digest"):
        asyncio.run(
            codex.run_codex_orchestrator(
                task_yaml=task_yaml,
                config=config,
            )
        )
    assert workspace_kernel.read_text() == "verified kernel\n"


@pytest.mark.parametrize("task_review", ["changed", "removed"])
def test_campaign_pins_review_id_across_task_reload_and_restores(
    monkeypatch,
    tmp_path,
    task_review,
):
    root = tmp_path / "campaign"
    root.mkdir()
    task_path = tmp_path / "task.yaml"
    task_path.write_text(_campaign_task_yaml(root, max_rounds=2, review_id="review-a"))
    _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 1,
            "active_review_id": "review-a",
            "next_experiment": "plan-a",
        },
    )
    workspace_kernel = tmp_path / "workspace-kernel.py"
    calls = 0
    review_reads = 0
    original_review_reader = codex._task_active_review_id

    def mutating_review_reader(task):
        nonlocal review_reads
        review_reads += 1
        review_id = original_review_reader(task)
        if review_reads == 3:
            workspace_kernel.write_text("task reload mutation\n")
        return review_id

    async def fake_exec(prompt, **kwargs):
        nonlocal calls
        calls += 1
        workspace_kernel.write_text("accepted candidate two\n")
        _publish_campaign_state(
            root,
            {
                "status": "CONTINUE_REQUIRED",
                "round": 2,
                "active_review_id": "review-a",
                "next_experiment": "plan-b",
            },
        )
        task = yaml.safe_load(task_path.read_text())
        if task_review == "changed":
            task["active_subagent_review"]["review_id"] = "review-b"
        else:
            del task["active_subagent_review"]
        task_path.write_text(yaml.safe_dump(task, sort_keys=False))
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "_task_active_review_id", mutating_review_reader)
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)

    with pytest.raises(
        RuntimeError,
        match="review_id changed or was removed",
    ):
        asyncio.run(
            codex.run_codex_orchestrator(
                task_path=task_path,
                config=_direct_config(tmp_path),
            )
        )

    assert calls == 1
    assert workspace_kernel.read_text() == "verified kernel\n"


def test_campaign_pins_full_task_contract_across_reload_and_restores(
    monkeypatch,
    tmp_path,
):
    root = tmp_path / "campaign"
    root.mkdir()
    task_path = tmp_path / "task.yaml"
    task_path.write_text(_campaign_task_yaml(root, max_rounds=2))
    _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 1,
            "next_experiment": "plan-a",
        },
    )
    workspace_kernel = tmp_path / "workspace-kernel.py"
    hash_calls = 0
    original_hash = codex._codex_task_contract_sha256

    def mutating_hash(task, rendered_yaml):
        nonlocal hash_calls
        hash_calls += 1
        digest = original_hash(task, rendered_yaml)
        if hash_calls == 3:
            workspace_kernel.write_text("task hash reload mutation\n")
        return digest

    async def fake_exec(prompt, **kwargs):
        workspace_kernel.write_text("accepted candidate two\n")
        _publish_campaign_state(
            root,
            {
                "status": "CONTINUE_REQUIRED",
                "round": 2,
                "next_experiment": "plan-b",
            },
        )
        task = yaml.safe_load(task_path.read_text())
        task["description"] = "agent changed the optimization objective"
        task_path.write_text(yaml.safe_dump(task, sort_keys=False))
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "_codex_task_contract_sha256", mutating_hash)
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)

    with pytest.raises(RuntimeError, match="full Codex campaign task contract"):
        asyncio.run(
            codex.run_codex_orchestrator(
                task_path=task_path,
                config=_direct_config(tmp_path),
            )
        )

    assert workspace_kernel.read_text() == "verified kernel\n"


@pytest.mark.parametrize("round_exit", ["terminal", "retryable_advanced"])
@pytest.mark.parametrize("task_mutation", ["semantic", "comment_only"])
def test_campaign_rechecks_full_task_before_accepting_published_state(
    monkeypatch,
    tmp_path,
    round_exit,
    task_mutation,
):
    root = tmp_path / "campaign"
    root.mkdir()
    task_path = tmp_path / "task.yaml"
    task_path.write_text(_campaign_task_yaml(root, max_rounds=1))
    _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 1,
            "next_experiment": "plan-a",
        },
    )
    workspace_kernel = tmp_path / "workspace-kernel.py"

    async def fake_exec(prompt, **kwargs):
        workspace_kernel.write_text("unaccepted round candidate\n")
        if round_exit == "terminal":
            _publish_campaign_state(
                root,
                {"status": "BEAT_BASELINE", "round": 2},
            )
        else:
            _publish_campaign_state(
                root,
                {
                    "status": "CONTINUE_REQUIRED",
                    "round": 2,
                    "next_experiment": "plan-b",
                },
            )
        if task_mutation == "semantic":
            task = yaml.safe_load(task_path.read_text())
            task["constraints"] = {"agent_replaced": True}
            task_path.write_text(yaml.safe_dump(task, sort_keys=False))
        else:
            task_path.write_text(task_path.read_text() + "\n# altered round instructions\n")
        if round_exit == "retryable_advanced":
            raise SDKResultError(
                SDKErrorKind.TRANSPORT,
                "process failed after publishing state",
            )
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)

    with pytest.raises(RuntimeError, match="full Codex campaign task contract"):
        asyncio.run(
            codex.run_codex_orchestrator(
                task_path=task_path,
                config=_direct_config(tmp_path),
            )
        )

    assert workspace_kernel.read_text() == "verified kernel\n"
    active = json.loads((_campaign_runtime(root) / "active-candidate.json").read_text())
    assert active["status"] == "CONTINUE_REQUIRED"
    assert active["round"] == 1


@pytest.mark.parametrize("mutation", ["semantic", "comment_only"])
def test_campaign_pins_full_task_contract_across_command_reentry(
    monkeypatch,
    tmp_path,
    mutation,
):
    root = tmp_path / "campaign"
    root.mkdir()
    task_path = tmp_path / "task.yaml"
    task_path.write_text(_campaign_task_yaml(root, max_rounds=1))
    _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 1,
            "next_experiment": "plan-a",
        },
    )
    workspace_kernel = tmp_path / "workspace-kernel.py"

    async def fake_exec(prompt, **kwargs):
        workspace_kernel.write_text("accepted candidate two\n")
        _publish_campaign_state(
            root,
            {
                "status": "CONTINUE_REQUIRED",
                "round": 2,
                "next_experiment": "plan-b",
            },
        )
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    config = _direct_config(tmp_path)

    asyncio.run(
        codex.run_codex_orchestrator(
            task_path=task_path,
            config=config,
        )
    )
    if mutation == "semantic":
        task = yaml.safe_load(task_path.read_text())
        task["commands"] = {"benchmark": "untrusted replacement command"}
        task_path.write_text(yaml.safe_dump(task, sort_keys=False))
    else:
        task_path.write_text(task_path.read_text() + "\n# changed prompt instructions\n")
    workspace_kernel.unlink()

    with pytest.raises(RuntimeError, match="full Codex campaign task contract"):
        asyncio.run(
            codex.run_codex_orchestrator(
                task_path=task_path,
                config=config,
            )
        )

    assert workspace_kernel.read_text() == "accepted candidate two\n"


def test_invalid_review_on_reentry_restores_and_releases_controller_lock(
    monkeypatch,
    tmp_path,
):
    root = tmp_path / "campaign"
    root.mkdir()
    task_path = tmp_path / "task.yaml"
    task_path.write_text(_campaign_task_yaml(root, max_rounds=1))
    _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 1,
            "next_experiment": "plan-a",
        },
    )
    workspace_kernel = tmp_path / "workspace-kernel.py"

    async def fake_exec(prompt, **kwargs):
        workspace_kernel.write_text("accepted candidate two\n")
        _publish_campaign_state(
            root,
            {
                "status": "CONTINUE_REQUIRED",
                "round": 2,
                "next_experiment": "plan-b",
            },
        )
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    config = _direct_config(tmp_path)
    asyncio.run(
        codex.run_codex_orchestrator(
            task_path=task_path,
            config=config,
        )
    )
    task = yaml.safe_load(task_path.read_text())
    task["active_subagent_review"] = {"review_id": " "}
    task_path.write_text(yaml.safe_dump(task, sort_keys=False))
    workspace_kernel.unlink()

    with pytest.raises(ValueError, match="review_id must be a non-empty string"):
        asyncio.run(
            codex.run_codex_orchestrator(
                task_path=task_path,
                config=config,
            )
        )

    assert workspace_kernel.read_text() == "accepted candidate two\n"
    lock = codex._acquire_codex_campaign_lock(root)
    lock.close()


def test_campaign_reentry_recovers_before_rejecting_poisoned_bundle_root(
    monkeypatch,
    tmp_path,
):
    root = tmp_path / "campaign"
    root.mkdir()
    task_yaml = _campaign_task_yaml(root, max_rounds=1)
    _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 1,
            "next_experiment": "plan-a",
        },
    )
    workspace_kernel = tmp_path / "workspace-kernel.py"

    async def fake_exec(prompt, **kwargs):
        workspace_kernel.write_text("accepted candidate two\n")
        _publish_campaign_state(
            root,
            {
                "status": "CONTINUE_REQUIRED",
                "round": 2,
                "next_experiment": "plan-b",
            },
        )
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    config = _direct_config(tmp_path)
    asyncio.run(
        codex.run_codex_orchestrator(
            task_yaml=task_yaml,
            config=config,
        )
    )
    bundle_root = root / "bundles"
    displaced = root / "displaced-bundles"
    bundle_root.rename(displaced)
    bundle_root.symlink_to(displaced, target_is_directory=True)
    workspace_kernel.unlink()

    with pytest.raises(ValueError, match="bundle_root cannot use symlinks"):
        asyncio.run(
            codex.run_codex_orchestrator(
                task_yaml=task_yaml,
                config=config,
            )
        )

    assert workspace_kernel.read_text() == "accepted candidate two\n"


def test_campaign_reentry_recovers_before_rejecting_controller_field_change(
    monkeypatch,
    tmp_path,
):
    root = tmp_path / "campaign"
    root.mkdir()
    task_path = tmp_path / "task.yaml"
    task_path.write_text(_campaign_task_yaml(root, max_rounds=1))
    _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 1,
            "next_experiment": "plan-a",
        },
    )
    workspace_kernel = tmp_path / "workspace-kernel.py"

    async def fake_exec(prompt, **kwargs):
        workspace_kernel.write_text("accepted candidate two\n")
        _publish_campaign_state(
            root,
            {
                "status": "CONTINUE_REQUIRED",
                "round": 2,
                "next_experiment": "plan-b",
            },
        )
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    config = _direct_config(tmp_path)
    asyncio.run(
        codex.run_codex_orchestrator(
            task_path=task_path,
            config=config,
        )
    )

    replacement = tmp_path / "replacement-kernel.py"
    replacement.write_text("replacement task target\n")
    task = yaml.safe_load(task_path.read_text())
    task["paths"]["kernel"] = str(replacement)
    kernel_contract = task["campaign_controller"]["kernel_artifact"]
    kernel_contract["workspace_path"] = str(replacement)
    kernel_contract["workspace_mode"] = replacement.stat().st_mode & 0o7777
    task_path.write_text(yaml.safe_dump(task, sort_keys=False))
    workspace_kernel.unlink()

    with pytest.raises(
        RuntimeError,
        match="persisted active candidate.*workspace_path",
    ):
        asyncio.run(
            codex.run_codex_orchestrator(
                task_path=task_path,
                config=config,
            )
        )

    assert workspace_kernel.read_text() == "accepted candidate two\n"
    assert replacement.read_text() == "replacement task target\n"


def test_campaign_deadline_survives_command_reentry(monkeypatch, tmp_path):
    root = tmp_path / "campaign"
    root.mkdir()
    task_yaml = _campaign_task_yaml(root)
    task = yaml.safe_load(task_yaml)
    campaign = codex._codex_campaign_config(task, workspace=str(tmp_path))
    assert campaign is not None
    _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 1,
            "next_experiment": "plan-a",
        },
    )
    lock = codex._acquire_codex_campaign_lock(root)
    try:
        budget = codex._load_codex_campaign_budget(
            lock,
            campaign,
            task_contract_sha256=codex._codex_task_contract_sha256(task, task_yaml),
        )
        budget["deadline_unix"] = 0
        lock.write_manifest("budget.json", budget)
    finally:
        lock.close()
    (tmp_path / "workspace-kernel.py").write_text("deadline partial mutation\n")
    launched = False

    async def fake_exec(prompt, **kwargs):
        nonlocal launched
        launched = True
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)

    asyncio.run(
        codex.run_codex_orchestrator(
            task_yaml=task_yaml,
            config=_direct_config(tmp_path),
        )
    )

    assert launched is False
    assert (tmp_path / "workspace-kernel.py").read_text() == "verified kernel\n"


def test_campaign_state_loader_rejects_duplicate_keys(tmp_path):
    state_path = tmp_path / "state.yaml"
    state_path.write_text("status: CONTINUE_REQUIRED\nstatus: BEAT_BASELINE\nround: 1\n")

    with pytest.raises(RuntimeError, match="duplicate key 'status'"):
        codex._read_codex_campaign_state(state_path)


def test_campaign_lock_detects_inode_replacement(tmp_path):
    lock = codex._acquire_codex_campaign_lock(tmp_path)
    displaced = lock.path.with_name("displaced.lock")
    try:
        lock.path.replace(displaced)
        lock.path.write_text("attacker replacement\n")
        with pytest.raises(RuntimeError, match="lock inode was replaced"):
            lock.verify()
    finally:
        lock.close()


@pytest.mark.parametrize("operation", ["ftruncate", "write", "fsync"])
def test_campaign_lock_releases_resources_after_metadata_failure(
    monkeypatch,
    tmp_path,
    operation,
):
    original = getattr(codex.os, operation)
    failed = False

    def fail_once(*args, **kwargs):
        nonlocal failed
        if not failed:
            failed = True
            raise OSError(f"injected {operation} failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(codex.os, operation, fail_once)
    with pytest.raises(OSError, match=f"injected {operation} failure"):
        codex._acquire_codex_campaign_lock(tmp_path)

    runtime = _campaign_runtime(tmp_path)
    open_targets = []
    for descriptor in Path("/proc/self/fd").iterdir():
        with contextlib.suppress(OSError):
            open_targets.append(os.readlink(descriptor))
    assert not any(
        target == str(runtime) or target.startswith(f"{runtime}/") for target in open_targets
    )

    lock = codex._acquire_codex_campaign_lock(tmp_path)
    lock.close()


def test_campaign_lock_completes_partial_metadata_write(monkeypatch, tmp_path):
    original_write = codex.os.write
    partial = True

    def write_one_byte_first(descriptor, payload):
        nonlocal partial
        if partial:
            partial = False
            return original_write(descriptor, payload[:1])
        return original_write(descriptor, payload)

    monkeypatch.setattr(codex.os, "write", write_one_byte_first)
    lock = codex._acquire_codex_campaign_lock(tmp_path)
    try:
        os.lseek(lock.descriptor, 0, os.SEEK_SET)
        metadata = os.read(lock.descriptor, 4096).decode()
    finally:
        lock.close()

    assert f"pid: {os.getpid()}\n" in metadata
    assert f"campaign_root: {tmp_path}\n" in metadata


def _strict_terminal_contract(*, require_pairwise_ratio=None):
    contract = {
        "trust": "self_attested",
        "shapes": {
            "seqlen_1024": {
                "max_candidate_ms": 0.32,
                "max_ratio": 0.9,
            },
            "seqlen_8192": {
                "max_candidate_ms": 10.0,
                "max_ratio": 0.95,
            },
        },
        "min_candidate_samples": 3,
        "min_reference_samples": 3,
        "correctness_shapes": [17, 31, 65],
        "resource_limits": {
            "indexed_vgpr": 512,
            "spills": 0,
            "scratch_bytes": 0,
        },
        "required_artifacts": ["kernel", "validation_report"],
    }
    if require_pairwise_ratio is not None:
        contract["require_pairwise_ratio"] = require_pairwise_ratio
        if require_pairwise_ratio is False:
            contract["pairwise_ratio_waiver"] = "exercise the aggregate median gate"
    return contract


def _strict_terminal_campaign(root, *, require_pairwise_ratio=None):
    task = yaml.safe_load(
        _campaign_task_yaml(
            root,
            terminal_evidence=_strict_terminal_contract(
                require_pairwise_ratio=require_pairwise_ratio,
            ),
        )
    )
    campaign = codex._codex_campaign_config(task)
    assert campaign is not None
    return campaign


def _verified_terminal_state(root):
    bundle = root / "bundles" / "terminal"
    bundle.mkdir(parents=True, exist_ok=True)
    kernel = bundle / "kernel.py"
    report = bundle / "validation.json"
    kernel.write_text("verified kernel\n")
    report.write_text('{"verified": true}\n')
    candidate_1024 = [0.30, 0.31, 0.32]
    reference_1024 = [0.39, 0.40, 0.41]
    candidate_8192 = [8.9, 9.0, 9.1]
    reference_8192 = [10.5, 10.6, 10.7]
    return {
        "status": "BEAT_BASELINE",
        "round": 5,
        "experiment_id": "exp-current",
        "attempted_mechanisms": [
            {"id": "exp-old"},
            {"id": "exp-current"},
        ],
        "terminal_evidence": {
            "round": 5,
            "experiment_id": "exp-current",
            "shapes": {
                "seqlen_1024": {
                    "candidate_samples_ms": candidate_1024,
                    "candidate_median_ms": 0.31,
                    "reference_samples_ms": reference_1024,
                    "reference_median_ms": 0.40,
                    "ratio": 0.31 / 0.40,
                    "cap_ms": 0.32,
                    "ratio_cap": 0.9,
                },
                "seqlen_8192": {
                    "candidate_samples_ms": candidate_8192,
                    "candidate_median_ms": 9.0,
                    "reference_samples_ms": reference_8192,
                    "reference_median_ms": 10.6,
                    "ratio": 9.0 / 10.6,
                    "cap_ms": 10.0,
                    "ratio_cap": 0.95,
                },
            },
            "correctness": {
                "passed": True,
                "shapes": [17, 31, 65],
            },
            "resources": {
                "passed": True,
                "indexed_vgpr": 512,
                "spills": 0,
                "scratch_bytes": 0,
            },
            "bundle": {
                "artifacts": {
                    "kernel": {
                        "path": "terminal/kernel.py",
                        "sha256": hashlib.sha256(kernel.read_bytes()).hexdigest(),
                    },
                    "validation_report": {
                        "path": "terminal/validation.json",
                        "sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
                    },
                },
            },
        },
    }


def _strict_previous_state():
    return {
        "status": "CONTINUE_REQUIRED",
        "round": 4,
        "next_experiment_id": "exp-current",
        "next_experiment": "try the current experiment",
        "attempted_mechanisms": [{"id": "exp-old"}],
    }


def test_terminal_contract_accepts_verified_all_shape_bundle(tmp_path):
    root = tmp_path / "campaign"
    root.mkdir()
    codex._validate_codex_campaign_state_contract(
        _strict_terminal_campaign(root),
        _verified_terminal_state(root),
        previous_state=_strict_previous_state(),
    )


def test_terminal_contract_accepts_exact_latency_and_ratio_boundaries(tmp_path):
    root = tmp_path / "campaign"
    root.mkdir()
    contract = _strict_terminal_contract()
    contract["shapes"]["seqlen_1024"] = {
        "max_candidate_ms": 0.25,
        "max_ratio": 0.5,
    }
    task = yaml.safe_load(
        _campaign_task_yaml(
            root,
            terminal_evidence=contract,
        )
    )
    campaign = codex._codex_campaign_config(task)
    assert campaign is not None
    state = _verified_terminal_state(root)
    shape = state["terminal_evidence"]["shapes"]["seqlen_1024"]
    shape["candidate_samples_ms"] = [0.25] * 3
    shape["candidate_median_ms"] = 0.25
    shape["reference_samples_ms"] = [0.5] * 3
    shape["reference_median_ms"] = 0.5
    shape["ratio"] = 0.5
    shape["cap_ms"] = 0.25
    shape["ratio_cap"] = 0.5

    codex._validate_codex_campaign_state_contract(
        campaign,
        state,
        previous_state=_strict_previous_state(),
    )


def test_terminal_pairwise_ratio_gate_defaults_fail_safe(tmp_path):
    root = tmp_path / "campaign"
    root.mkdir()
    campaign = _strict_terminal_campaign(root)
    state = _verified_terminal_state(root)
    state["terminal_evidence"]["shapes"]["seqlen_1024"]["reference_samples_ms"][0] = 0.32

    with pytest.raises(RuntimeError, match="paired sample 0 ratio .* exceeds"):
        codex._validate_codex_campaign_state_contract(
            campaign,
            state,
            previous_state=_strict_previous_state(),
        )


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("paired_ratio", "paired sample 0 ratio .* exceeds ratio cap"),
        ("median_ratio", "exceeds ratio cap"),
        ("candidate_cap", "exceeds candidate cap"),
        ("reported_candidate_cap", "cap_ms does not match"),
        ("reported_ratio_cap", "ratio_cap does not match"),
        ("resource_limit", "resource 'indexed_vgpr' exceeds"),
    ],
)
def test_terminal_contract_enforces_exact_gate_boundaries(tmp_path, case, message):
    root = tmp_path / "campaign"
    root.mkdir()
    campaign = _strict_terminal_campaign(
        root,
        require_pairwise_ratio=False if case == "median_ratio" else None,
    )
    state = _verified_terminal_state(root)
    evidence = state["terminal_evidence"]
    shape = evidence["shapes"]["seqlen_1024"]

    if case in {"paired_ratio", "median_ratio"}:
        candidate = 0.3 * math.nextafter(0.9, math.inf)
        computed_ratio = candidate / 0.3
        assert computed_ratio > 0.9
        shape["candidate_samples_ms"] = [candidate] * 3
        shape["candidate_median_ms"] = candidate
        shape["reference_samples_ms"] = [0.3] * 3
        shape["reference_median_ms"] = 0.3
        shape["ratio"] = computed_ratio
    elif case == "candidate_cap":
        candidate = math.nextafter(0.32, math.inf)
        shape["candidate_samples_ms"] = [candidate] * 3
        shape["candidate_median_ms"] = candidate
        shape["ratio"] = candidate / shape["reference_median_ms"]
    elif case == "reported_candidate_cap":
        shape["cap_ms"] = math.nextafter(0.32, math.inf)
    elif case == "reported_ratio_cap":
        shape["ratio_cap"] = math.nextafter(0.9, math.inf)
    else:
        evidence["resources"]["indexed_vgpr"] = math.nextafter(512.0, math.inf)

    with pytest.raises(RuntimeError, match=message):
        codex._validate_codex_campaign_state_contract(
            campaign,
            state,
            previous_state=_strict_previous_state(),
        )


@pytest.mark.parametrize("case", ["absolute", "parent_escape"])
def test_terminal_contract_rejects_nonrelative_artifact_paths(tmp_path, case):
    root = tmp_path / "campaign"
    root.mkdir()
    campaign = _strict_terminal_campaign(root)
    state = _verified_terminal_state(root)
    artifact = state["terminal_evidence"]["bundle"]["artifacts"]["kernel"]
    if case == "absolute":
        artifact["path"] = str(root / "bundles" / "terminal" / "kernel.py")
    else:
        artifact["path"] = "../workspace-kernel.py"

    with pytest.raises(RuntimeError, match="path must be relative"):
        codex._validate_codex_campaign_state_contract(
            campaign,
            state,
            previous_state=_strict_previous_state(),
        )


def test_terminal_contract_rejects_symlink_artifact(tmp_path):
    root = tmp_path / "campaign"
    root.mkdir()
    campaign = _strict_terminal_campaign(root)
    state = _verified_terminal_state(root)
    link = root / "bundles" / "terminal" / "link.py"
    link.symlink_to(tmp_path / "workspace-kernel.py")
    artifact = state["terminal_evidence"]["bundle"]["artifacts"]["kernel"]
    artifact["path"] = "terminal/link.py"

    with pytest.raises(RuntimeError, match="uses a symlink"):
        codex._validate_codex_campaign_state_contract(
            campaign,
            state,
            previous_state=_strict_previous_state(),
        )


def test_terminal_contract_rejects_duplicate_artifact_paths(tmp_path):
    root = tmp_path / "campaign"
    root.mkdir()
    campaign = _strict_terminal_campaign(root)
    state = _verified_terminal_state(root)
    artifacts = state["terminal_evidence"]["bundle"]["artifacts"]
    artifacts["validation_report"] = dict(artifacts["kernel"])

    with pytest.raises(RuntimeError, match="duplicate bundle artifact path"):
        codex._validate_codex_campaign_state_contract(
            campaign,
            state,
            previous_state=_strict_previous_state(),
        )


def test_terminal_contract_rejects_hardlinked_artifact_identity(tmp_path):
    root = tmp_path / "campaign"
    root.mkdir()
    campaign = _strict_terminal_campaign(root)
    state = _verified_terminal_state(root)
    artifacts = state["terminal_evidence"]["bundle"]["artifacts"]
    kernel = root / "bundles" / artifacts["kernel"]["path"]
    hardlink = root / "bundles" / "terminal" / "validation-hardlink.json"
    hardlink.hardlink_to(kernel)
    artifacts["validation_report"] = {
        "path": "terminal/validation-hardlink.json",
        "sha256": artifacts["kernel"]["sha256"],
    }

    with pytest.raises(RuntimeError, match="file identity \\(hardlink\\)"):
        codex._validate_codex_campaign_state_contract(
            campaign,
            state,
            previous_state=_strict_previous_state(),
        )


def test_terminal_contract_rejects_symlinked_bundle_root(tmp_path):
    root = tmp_path / "campaign"
    root.mkdir()
    campaign = _strict_terminal_campaign(root)
    state = _verified_terminal_state(root)
    external = tmp_path / "external-bundle"
    (root / "bundles").replace(external)
    (root / "bundles").symlink_to(external, target_is_directory=True)

    with pytest.raises(RuntimeError, match="immutable bundle root"):
        codex._validate_codex_campaign_state_contract(
            campaign,
            state,
            previous_state=_strict_previous_state(),
        )


def test_terminal_contract_binds_source_to_workspace_kernel(tmp_path):
    root = tmp_path / "campaign"
    root.mkdir()
    campaign = _strict_terminal_campaign(root)
    state = _verified_terminal_state(root)
    (tmp_path / "workspace-kernel.py").write_text("different live kernel\n")

    with pytest.raises(RuntimeError, match="does not match active workspace kernel"):
        codex._validate_codex_campaign_state_contract(
            campaign,
            state,
            previous_state=_strict_previous_state(),
        )


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("missing_shape", "missing shape 'seqlen_8192'"),
        ("too_few_samples", "requires at least 3 samples"),
        ("wrong_ratio", "ratio does not match"),
        ("over_cap", "exceeds candidate cap"),
        ("missing_correctness", "missing correctness shapes 65"),
        ("resource_over_limit", "resource 'indexed_vgpr' exceeds"),
        ("wrong_bundle_hash", "sha256 does not match"),
    ],
)
def test_terminal_contract_rejects_incomplete_or_failing_evidence(
    tmp_path,
    case,
    message,
):
    root = tmp_path / "campaign"
    root.mkdir()
    campaign = _strict_terminal_campaign(root)
    state = _verified_terminal_state(root)
    evidence = state["terminal_evidence"]

    if case == "missing_shape":
        del evidence["shapes"]["seqlen_8192"]
    elif case == "too_few_samples":
        evidence["shapes"]["seqlen_1024"]["candidate_samples_ms"] = [0.30, 0.31]
    elif case == "wrong_ratio":
        evidence["shapes"]["seqlen_1024"]["ratio"] = 0.1
    elif case == "over_cap":
        shape = evidence["shapes"]["seqlen_1024"]
        shape["candidate_samples_ms"] = [0.33, 0.33, 0.33]
        shape["candidate_median_ms"] = 0.33
        shape["ratio"] = 0.33 / 0.40
    elif case == "missing_correctness":
        evidence["correctness"]["shapes"] = [17, 31]
    elif case == "resource_over_limit":
        evidence["resources"]["indexed_vgpr"] = 513
    elif case == "wrong_bundle_hash":
        evidence["bundle"]["artifacts"]["kernel"]["sha256"] = "0" * 64

    with pytest.raises(RuntimeError, match=message):
        codex._validate_codex_campaign_state_contract(
            campaign,
            state,
            previous_state=_strict_previous_state(),
        )


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("stale_round", "round must advance monotonically"),
        ("changed_id", "experiment_id must equal active next_experiment_id"),
    ],
)
def test_terminal_contract_rejects_stale_round_or_changed_experiment_id(
    tmp_path,
    case,
    message,
):
    root = tmp_path / "campaign"
    root.mkdir()
    campaign = _strict_terminal_campaign(root)
    state = _verified_terminal_state(root)
    if case == "stale_round":
        state["round"] = 4
        state["terminal_evidence"]["round"] = 4
    else:
        state["experiment_id"] = "exp-substituted"
        state["terminal_evidence"]["experiment_id"] = "exp-substituted"

    with pytest.raises(RuntimeError, match=message):
        codex._validate_codex_campaign_state_contract(
            campaign,
            state,
            previous_state=_strict_previous_state(),
        )


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("unequal_lengths", "sample arrays must have equal length"),
        ("one_pair_loses", "paired sample 0 ratio .* exceeds ratio cap"),
    ],
)
def test_terminal_pairwise_ratio_rejects_unpaired_or_losing_process(
    tmp_path,
    case,
    message,
):
    root = tmp_path / "campaign"
    root.mkdir()
    campaign = _strict_terminal_campaign(root, require_pairwise_ratio=True)
    state = _verified_terminal_state(root)
    shape = state["terminal_evidence"]["shapes"]["seqlen_1024"]
    if case == "unequal_lengths":
        shape["reference_samples_ms"].append(0.42)
    else:
        shape["reference_samples_ms"][0] = 0.32

    with pytest.raises(RuntimeError, match=message):
        codex._validate_codex_campaign_state_contract(
            campaign,
            state,
            previous_state=_strict_previous_state(),
        )


def test_direct_campaign_rejects_beat_without_terminal_evidence(
    monkeypatch,
    tmp_path,
):
    root = tmp_path / "campaign"
    root.mkdir()
    state_path = root / "state.yaml"
    _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 1,
            "next_experiment_id": "exp-current",
            "next_experiment": "run the measured experiment",
            "attempted_mechanisms": [],
        },
    )

    async def fake_exec(prompt, **kwargs):
        state_path.write_text(
            yaml.safe_dump(
                {
                    "status": "BEAT_BASELINE",
                    "round": 2,
                    "experiment_id": "exp-current",
                    "attempted_mechanisms": [{"id": "exp-current"}],
                }
            )
        )
        return codex.CodexExecResult(final_text="claimed victory", completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)

    with pytest.raises(RuntimeError, match="terminal_evidence.*must be a mapping"):
        asyncio.run(
            codex.run_codex_orchestrator(
                task_yaml=_campaign_task_yaml(
                    root,
                    terminal_evidence=_strict_terminal_contract(),
                ),
                config=_direct_config(tmp_path),
            )
        )


def test_terminal_contract_requires_ratio_strictly_below_one(tmp_path):
    root = tmp_path / "campaign"
    root.mkdir()
    task = yaml.safe_load(_campaign_task_yaml(root))
    task["campaign_controller"]["terminal_evidence"]["shapes"]["unit"]["max_ratio"] = 1.0

    with pytest.raises(ValueError, match="less than 1.0 to beat the baseline"):
        codex._codex_campaign_config(task, workspace=str(tmp_path))


def test_controller_runtime_rejects_public_directory_without_chmod(
    monkeypatch,
):
    before = stat.S_IMODE(Path("/tmp").stat().st_mode)
    monkeypatch.setenv(
        "KERNEL_AGENTS_CODEX_CONTROLLER_RUNTIME_DIR",
        "/tmp",
    )

    with pytest.raises(RuntimeError, match="cannot use Codex controller"):
        codex._controller_runtime_dir()

    assert stat.S_IMODE(Path("/tmp").stat().st_mode) == before


def test_campaign_state_fifo_is_rejected_without_launch(monkeypatch, tmp_path):
    root = tmp_path / "campaign"
    root.mkdir()
    os.mkfifo(root / "state.yaml")
    launched = False

    async def fake_exec(prompt, **kwargs):
        nonlocal launched
        launched = True
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)

    with pytest.raises(RuntimeError, match="campaign state.*not a regular file"):
        asyncio.run(
            codex.run_codex_orchestrator(
                task_yaml=_campaign_task_yaml(root),
                config=_direct_config(tmp_path),
            )
        )
    assert launched is False


def test_task_reload_fifo_is_rejected_and_restores_state(
    monkeypatch,
    tmp_path,
):
    root = tmp_path / "campaign"
    root.mkdir()
    task_path = tmp_path / "task.yaml"
    task_path.write_text(_campaign_task_yaml(root, max_rounds=1))
    initial_state = _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 1,
            "next_experiment": "plan-a",
        },
    )
    workspace_kernel = tmp_path / "workspace-kernel.py"
    initial_kernel = workspace_kernel.read_bytes()

    async def fake_exec(prompt, **kwargs):
        workspace_kernel.write_text("unaccepted mutation\n")
        task_path.unlink()
        os.mkfifo(task_path)
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)

    with pytest.raises(RuntimeError, match="Codex task YAML.*not a regular file"):
        asyncio.run(
            codex.run_codex_orchestrator(
                task_path=task_path,
                config=_direct_config(tmp_path),
            )
        )

    assert workspace_kernel.read_bytes() == initial_kernel
    assert yaml.safe_load((root / "state.yaml").read_text()) == initial_state


def test_campaign_yaml_rejects_aliases_and_large_node_graph(tmp_path):
    state_path = tmp_path / "state.yaml"
    state_path.write_text("seed: &seed [x]\ncopy: *seed\n")
    with pytest.raises(RuntimeError, match="YAML aliases are not allowed"):
        codex._read_codex_campaign_state(state_path)

    state_path.write_text("items:\n" + "  - 0\n" * codex._CODEX_MAX_YAML_NODES)
    with pytest.raises(RuntimeError, match="node limit"):
        codex._read_codex_campaign_state(state_path)


@pytest.mark.parametrize("kind", ["fifo", "oversize"])
def test_campaign_bundle_artifact_is_regular_and_bounded(tmp_path, kind):
    root = tmp_path / "campaign"
    root.mkdir()
    task = yaml.safe_load(_campaign_task_yaml(root))
    campaign = codex._codex_campaign_config(task, workspace=str(tmp_path))
    assert campaign is not None
    reported = "0" * 64
    artifact_path = root / "bundles" / reported / "kernel.py"
    artifact_path.parent.mkdir(parents=True)
    if kind == "fifo":
        os.mkfifo(artifact_path)
        message = "not a regular file"
    else:
        with artifact_path.open("wb") as stream:
            stream.truncate(codex._CODEX_MAX_ARTIFACT_BYTES + 1)
        message = "byte limit"
    state = {
        "status": "CONTINUE_REQUIRED",
        "round": 1,
        "next_experiment": "plan-a",
        "candidate_artifact": {
            "role": "kernel",
            "path": f"{reported}/kernel.py",
            "sha256": reported,
        },
    }

    with pytest.raises(RuntimeError, match=message):
        codex._validate_codex_campaign_state_contract(
            campaign,
            state,
            previous_state=None,
        )


def _nested_promoted_candidate(tmp_path):
    root = tmp_path / "campaign"
    root.mkdir()
    workspace_parent = tmp_path / "workspace"
    workspace_parent.mkdir()
    workspace_kernel = workspace_parent / "kernel.py"
    workspace_kernel.write_text("accepted kernel\n")
    task = yaml.safe_load(_campaign_task_yaml(root))
    task["paths"]["kernel"] = str(workspace_kernel)
    contract = task["campaign_controller"]["kernel_artifact"]
    contract["workspace_path"] = str(workspace_kernel)
    contract["workspace_mode"] = stat.S_IMODE(workspace_kernel.stat().st_mode)
    campaign = codex._codex_campaign_config(task, workspace=str(tmp_path))
    assert campaign is not None
    digest = hashlib.sha256(workspace_kernel.read_bytes()).hexdigest()
    bundle = root / "bundles" / digest / "kernel.py"
    bundle.parent.mkdir(parents=True)
    bundle.write_bytes(workspace_kernel.read_bytes())
    state = {
        "status": "CONTINUE_REQUIRED",
        "round": 1,
        "next_experiment": "plan-a",
        "candidate_artifact": {
            "role": "kernel",
            "path": f"{digest}/kernel.py",
            "sha256": digest,
        },
    }
    verified = codex._validate_codex_campaign_state_contract(
        campaign,
        state,
        previous_state=None,
    )
    assert verified is not None
    lock = codex._acquire_codex_campaign_lock(root)
    promoted = codex._promote_codex_candidate_to_cas(
        lock,
        campaign,
        verified,
    )
    return campaign, lock, promoted, workspace_parent, workspace_kernel


def test_workspace_restore_rejects_parent_directory_swap(tmp_path):
    campaign, lock, promoted, parent, _ = _nested_promoted_candidate(tmp_path)
    original_parent = tmp_path / "workspace-original"
    outside = tmp_path / "outside"
    outside.mkdir()
    parent.rename(original_parent)
    parent.symlink_to(outside, target_is_directory=True)
    try:
        with pytest.raises(RuntimeError, match="workspace kernel parent"):
            codex._restore_codex_workspace_candidate(
                lock,
                campaign,
                promoted,
            )
        assert not (outside / "kernel.py").exists()
    finally:
        lock.close()


def test_workspace_restore_detects_named_temporary_swap(
    monkeypatch,
    tmp_path,
):
    campaign, lock, promoted, parent, workspace_kernel = _nested_promoted_candidate(tmp_path)
    workspace_kernel.write_text("incumbent must survive\n")
    original_verify = codex._verify_named_directory_identity
    workspace_verifications = 0

    def swap_after_copy(path, **kwargs):
        nonlocal workspace_verifications
        result = original_verify(path, **kwargs)
        if kwargs["label"] == "workspace kernel parent":
            workspace_verifications += 1
            if workspace_verifications == 2:
                temporary = next(parent.glob(".kernel.py.codex-restore-*"))
                temporary.unlink()
                temporary.write_text("attacker bytes\n")
        return result

    monkeypatch.setattr(
        codex,
        "_verify_named_directory_identity",
        swap_after_copy,
    )
    try:
        with pytest.raises(RuntimeError, match="temporary inode was replaced"):
            codex._restore_codex_workspace_candidate(
                lock,
                campaign,
                promoted,
            )
        assert workspace_kernel.read_text() == "incumbent must survive\n"
    finally:
        lock.close()


def test_campaign_reentry_recovers_malformed_state_from_controller_cas(
    monkeypatch,
    tmp_path,
):
    root = tmp_path / "campaign"
    root.mkdir()
    task_yaml = _campaign_task_yaml(root, max_rounds=1)
    _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 1,
            "next_experiment": "plan-a",
        },
    )
    workspace_kernel = tmp_path / "workspace-kernel.py"
    calls = 0

    async def fake_exec(prompt, **kwargs):
        nonlocal calls
        calls += 1
        workspace_kernel.write_text("accepted round two\n")
        _publish_campaign_state(
            root,
            {
                "status": "CONTINUE_REQUIRED",
                "round": 2,
                "next_experiment": "plan-b",
            },
        )
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    config = _direct_config(tmp_path)
    asyncio.run(
        codex.run_codex_orchestrator(
            task_yaml=task_yaml,
            config=config,
        )
    )

    (root / "state.yaml").write_text("broken: [\n")
    workspace_kernel.write_text("unaccepted crash bytes\n")
    asyncio.run(
        codex.run_codex_orchestrator(
            task_yaml=task_yaml,
            config=config,
        )
    )

    assert calls == 1
    assert workspace_kernel.read_text() == "accepted round two\n"
    assert yaml.safe_load((root / "state.yaml").read_text())["round"] == 2


def test_campaign_root_symlink_cannot_obtain_fresh_budget(
    monkeypatch,
    tmp_path,
):
    root = tmp_path / "campaign"
    root.mkdir()
    task_yaml = _campaign_task_yaml(root, max_rounds=1)
    _publish_campaign_state(
        root,
        {
            "status": "CONTINUE_REQUIRED",
            "round": 1,
            "next_experiment": "plan-a",
        },
    )
    workspace_kernel = tmp_path / "workspace-kernel.py"
    calls = 0

    async def fake_exec(prompt, **kwargs):
        nonlocal calls
        calls += 1
        workspace_kernel.write_text("accepted round two\n")
        _publish_campaign_state(
            root,
            {
                "status": "CONTINUE_REQUIRED",
                "round": 2,
                "next_experiment": "plan-b",
            },
        )
        return codex.CodexExecResult(completed=True)

    monkeypatch.setattr(codex, "_single_fellow_context", lambda *args: "")
    monkeypatch.setattr(codex, "run_codex_exec", fake_exec)
    config = _direct_config(tmp_path)
    asyncio.run(
        codex.run_codex_orchestrator(
            task_yaml=task_yaml,
            config=config,
        )
    )
    runtime = _campaign_runtime(root)
    budget_before = json.loads((runtime / "budget.json").read_text())

    original_root = tmp_path / "campaign-original"
    replacement = tmp_path / "campaign-replacement"
    root.rename(original_root)
    replacement.mkdir()
    root.symlink_to(replacement, target_is_directory=True)

    with pytest.raises(RuntimeError, match="campaign root"):
        asyncio.run(
            codex.run_codex_orchestrator(
                task_yaml=task_yaml,
                config=config,
            )
        )

    assert calls == 1
    assert json.loads((runtime / "budget.json").read_text()) == budget_before


def test_direct_candidate_policy_escalates_after_two_small_failures():
    records = [
        {"outcome": "performance_cmd_failed", "changed_lines": 8},
        {"outcome": "accepted_best_cmd_failed", "changed_lines": 12},
    ]

    assert codex._direct_structural_required(
        records, escalate_after=2, max_changed_lines=40
    )


def test_diff_term_policy_checks_only_added_source():
    diff = """\
--- a/kernel.py
+++ b/kernel.py
@@ -1 +1,2 @@
-old_intrinsic(side_effect=True)
+llvm.inline_asm(has_side_effects=True)
+readlane(value)
"""

    assert codex._diff_term_failures(
        diff,
        required=("llvm.inline_asm", "readlane"),
        forbidden=("old_intrinsic(side_effect",),
    ) == ([], [])
    assert codex._diff_term_failures(
        diff,
        required=("missing_api",),
        forbidden=("has_side_effects=true",),
    ) == (["missing_api"], ["has_side_effects=true"])


def test_direct_candidate_policy_resets_on_keep_or_structural_attempt():
    keep_reset = [
        {"outcome": "performance_cmd_failed", "changed_lines": 8},
        {"outcome": "retained", "changed_lines": 6},
        {"outcome": "performance_cmd_failed", "changed_lines": 7},
    ]
    structural_reset = [
        {"outcome": "performance_cmd_failed", "changed_lines": 8},
        {"outcome": "performance_cmd_failed", "changed_lines": 80},
        {"outcome": "performance_cmd_failed", "changed_lines": 7},
    ]

    assert not codex._direct_structural_required(
        keep_reset, escalate_after=2, max_changed_lines=40
    )
    assert not codex._direct_structural_required(
        structural_reset, escalate_after=2, max_changed_lines=40
    )

    assert codex._direct_structural_required(
        [
            {"outcome": "performance_cmd_failed", "changed_lines": 8},
            {"outcome": "performance_cmd_failed", "changed_lines": 9},
            {"outcome": "performance_cmd_failed", "changed_lines": 80},
        ],
        escalate_after=2,
        max_changed_lines=40,
    )


def test_direct_candidate_diff_and_restore_cover_allowed_untracked_files(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    tracked = repo / "kernel.py"
    tracked.write_text("value = 1\n")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "kernel.py"], cwd=repo, check=True)
    subprocess.run(
        [
            "git", "-c", "user.name=Test", "-c", "user.email=test@example.com",
            "commit", "-m", "base",
        ],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    tracked.write_text("value = 2\n")
    added = repo / "helper.py"
    added.write_text("helper = True\n")

    diff = codex._direct_dirty_diff(repo, {"kernel.py", "helper.py"})

    assert "value = 2" in diff and "helper = True" in diff
    codex._restore_direct_patch_candidate(repo, {"kernel.py", "helper.py"})
    assert tracked.read_text() == "value = 1\n"
    assert not added.exists()
