# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for robust claude CLI resolution (RCA root cause 1): env override,
PATH discovery, and graceful fallback when the binary is absent."""

from __future__ import annotations

import os
import stat

from kernel_agents.orchestrator.agent import _resolve_claude_cli


def _make_exe(path):
    path.write_text("#!/bin/sh\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return str(path)


def test_env_override_forge_claude_bin(tmp_path, monkeypatch):
    exe = _make_exe(tmp_path / "claude")
    monkeypatch.setenv("FORGE_CLAUDE_BIN", exe)
    monkeypatch.delenv("CLAUDE_CLI_PATH", raising=False)
    assert _resolve_claude_cli() == exe


def test_env_override_claude_cli_path(tmp_path, monkeypatch):
    exe = _make_exe(tmp_path / "claude")
    monkeypatch.delenv("FORGE_CLAUDE_BIN", raising=False)
    monkeypatch.setenv("CLAUDE_CLI_PATH", exe)
    assert _resolve_claude_cli() == exe


def test_env_override_ignored_when_not_executable(tmp_path, monkeypatch):
    # A non-existent override must not be returned; falls through to which/search,
    # ending at either a real executable on this host or the bare name.
    bad = str(tmp_path / "nope")
    monkeypatch.setenv("FORGE_CLAUDE_BIN", bad)
    monkeypatch.delenv("CLAUDE_CLI_PATH", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    result = _resolve_claude_cli()
    assert result != bad
    assert result == "claude" or (os.path.isfile(result) and os.access(result, os.X_OK))


def test_path_discovery(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    exe = _make_exe(bindir / "claude")
    monkeypatch.delenv("FORGE_CLAUDE_BIN", raising=False)
    monkeypatch.delenv("CLAUDE_CLI_PATH", raising=False)
    monkeypatch.setenv("PATH", str(bindir))
    assert _resolve_claude_cli() == exe


def test_resolve_returns_existing_or_bare(tmp_path, monkeypatch):
    # With no env override and a stripped PATH, the resolver returns either a
    # real existing executable (a common prefix on this host) or the bare name
    # "claude" as last resort -- never a stale path that does not exist.
    monkeypatch.delenv("FORGE_CLAUDE_BIN", raising=False)
    monkeypatch.delenv("CLAUDE_CLI_PATH", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    result = _resolve_claude_cli()
    assert result == "claude" or (os.path.isfile(result) and os.access(result, os.X_OK))
