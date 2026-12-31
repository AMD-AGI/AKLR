# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for upstream skill fetching (`kernel-agents skills sync`).

Split in two:
  - unit tests (no network) — registry shape, fail-soft on bad/unknown repos,
    cache-detection semantics, JSON override;
  - one integration test that actually shallow-fetches a real public upstream
    (ROCm/FlyDSL) and asserts skills land — auto-skipped when offline so
    CI without network stays green.
"""

from __future__ import annotations

import socket

import pytest

from kernel_agents.knowledge.upstream_skills import (
    UPSTREAM_SKILL_REPOS,
    UpstreamRepo,
    cached_upstream_dir,
    load_upstream_registry,
    sync_upstream_skill,
)


def _online(host: str = "github.com", port: int = 443, timeout: float = 3.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


ONLINE = _online()


# ─── unit — no network ───────────────────────────────────────────────────────

def test_registry_is_wellformed():
    assert UPSTREAM_SKILL_REPOS, "registry is empty"
    for backend, repo in UPSTREAM_SKILL_REPOS.items():
        assert repo.url.startswith("https://"), f"{backend}: non-https url"
        assert ".claude" in repo.sparse_paths, f"{backend}: doesn't fetch .claude"
        # docs/ must NOT be fetched (keeps the cache small)
        assert "docs" not in repo.sparse_paths


def test_sync_unknown_backend_is_no_upstream(tmp_path):
    r = sync_upstream_skill("no-such-backend", tmp_path)
    assert r.status == "no_upstream" and not r.ok and r.path is None


def test_sync_bad_repo_fails_soft(tmp_path):
    """A bad URL must return an error status, never raise."""
    reg = {"fake": UpstreamRepo("file:///definitely/not/a/repo.git")}
    r = sync_upstream_skill("fake", tmp_path, registry=reg, timeout=30)
    assert not r.ok
    assert r.status.startswith("error"), r.status


def test_cached_upstream_dir_requires_real_skills(tmp_path):
    # nothing cached
    assert cached_upstream_dir("flydsl", None) is None
    assert cached_upstream_dir("flydsl", tmp_path) is None

    # a cache with a real .claude/skills counts
    sk = tmp_path / "flydsl" / ".claude" / "skills" / "some-skill"
    sk.mkdir(parents=True)
    (sk / "SKILL.md").write_text("# Some skill\n")
    assert cached_upstream_dir("flydsl", tmp_path) == tmp_path / "flydsl"

    # a cache with ONLY docs/ does NOT count (must fall through to the pack)
    (tmp_path / "hip" / "docs").mkdir(parents=True)
    assert cached_upstream_dir("hip", tmp_path) is None

    # an AGENTS.md alone counts
    (tmp_path / "triton").mkdir()
    (tmp_path / "triton" / "AGENTS.md").write_text("# agents\n")
    assert cached_upstream_dir("triton", tmp_path) == tmp_path / "triton"


def test_registry_json_override_overlays_builtins(tmp_path):
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "upstream_repos.json").write_text(
        '{"foo": {"url": "https://example.com/foo", "ref": "main"}}'
    )
    reg = load_upstream_registry(kb)
    assert reg["foo"].url == "https://example.com/foo"
    assert reg["foo"].ref == "main"
    assert "flydsl" in reg  # built-ins preserved


def test_malformed_override_falls_back_to_builtins(tmp_path):
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "upstream_repos.json").write_text("{ not valid json ")
    reg = load_upstream_registry(kb)
    assert reg == UPSTREAM_SKILL_REPOS


# ─── integration — needs network (auto-skipped offline) ──────────────────────

@pytest.mark.skipif(not ONLINE, reason="no network to github.com")
def test_fetch_real_upstream_flydsl(tmp_path):
    """Shallow-sparse fetch a real public upstream and confirm skills arrive."""
    r = sync_upstream_skill("flydsl", tmp_path, timeout=180)
    assert r.ok, f"sync failed: {r.status}"
    assert r.head and len(r.head) >= 7
    cached = cached_upstream_dir("flydsl", tmp_path)
    assert cached is not None, "cache dir not usable after sync"
    skills = list(cached.glob(".claude/skills/*/SKILL.md"))
    assert skills, "upstream shipped no .claude/skills"
