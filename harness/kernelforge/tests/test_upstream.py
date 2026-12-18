# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Read-only upstream staleness checks."""

from __future__ import annotations

import subprocess

from kernel_agents.workspace.upstream import split_ref, upstream_status


def _git(repo, *args):
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def _repo(tmp_path):
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "-b", "main")
    _git(upstream, "config", "user.email", "t@example.com")
    _git(upstream, "config", "user.name", "t")
    (upstream / "kernel.cu").write_text("v = 0;\n")
    (upstream / "other.py").write_text("x = 0\n")
    _git(upstream, "add", ".")
    _git(upstream, "commit", "-m", "base")
    work = tmp_path / "work"
    _git(tmp_path, "clone", "-q", str(upstream), str(work))
    _git(work, "config", "user.email", "t@example.com")
    _git(work, "config", "user.name", "t")
    _git(work, "checkout", "-b", "campaign")
    return upstream, work


def test_split_ref_only_treats_configured_remotes_as_prefixes():
    assert split_ref("origin/main", {"origin"}) == ("origin", "main")
    assert split_ref("feature/x", {"origin"}) == (None, "feature/x")
    assert split_ref("main") == (None, "main")


def test_status_counts_upstream_commits_missing_from_head(tmp_path):
    upstream, work = _repo(tmp_path)
    assert upstream_status(work, "origin/main").behind == 0
    (upstream / "other.py").write_text("x = 1\n")
    _git(upstream, "commit", "-am", "upstream moves")
    status = upstream_status(work, "origin/main")
    assert status.fetched and status.resolved and status.behind == 1
    assert not upstream_status(work, "origin/nope").resolved
