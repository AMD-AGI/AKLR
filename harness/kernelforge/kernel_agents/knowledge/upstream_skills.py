# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fetch each library's OWN agent skills from its upstream repo, on demand.

A vendored skill pack is just a pinned cache of upstream docs — redundant when you
have network. This module lets a fellow pull the library's own `.claude/skills` /
`AGENTS.md` straight from upstream into a local cache, so it is fresh rather than
frozen. Precedence at read time (build_fellow_skill_context):

    1. workspace checkout's own .claude/skills   (version-matched — best)
    2. upstream fetch cached here                (fresh, needs network)
    3. external skill pack via $KERNEL_AGENTS_SKILLS_DIR   (optional offline fallback)

Fetching is a shallow **sparse** clone (only `.claude`/`docs`/root-md), so it is
small and fast. All operations are fail-soft: no network / auth failure / missing
repo returns an error status and the caller falls through to the next tier.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class UpstreamRepo:
    url: str
    ref: str | None = None            # branch/tag; None = repo default branch
    # Fetch only the agent-knowledge bits — NOT docs/ trees (those are large and the
    # vendored pack already covers docs). Skills are tiny, so the cache stays small.
    sparse_paths: tuple[str, ...] = (".claude", "AGENTS.md", "CLAUDE.md")


# Seeded from the real remotes of local checkouts + well-known upstreams. Override
# per-site with knowledge_base/skills_pack/upstream_repos.json (same schema) — no
# code change needed. Entries whose repo has no `.claude/skills` simply yield nothing.
UPSTREAM_SKILL_REPOS: dict[str, UpstreamRepo] = {
    "flydsl": UpstreamRepo("https://github.com/ROCm/FlyDSL"),
    "triton": UpstreamRepo("https://github.com/triton-lang/triton"),
    "hip": UpstreamRepo("https://github.com/HazyResearch/HipKittens"),
}


def load_upstream_registry(kb_dir: str | Path | None = None) -> dict[str, UpstreamRepo]:
    """Built-in registry, overlaid with knowledge_base/upstream_repos.json if present."""
    registry = dict(UPSTREAM_SKILL_REPOS)
    if kb_dir:
        override = Path(kb_dir) / "upstream_repos.json"
        if override.exists():
            try:
                data = json.loads(override.read_text(encoding="utf-8"))
                for backend, spec in data.items():
                    registry[backend] = UpstreamRepo(
                        url=spec["url"],
                        ref=spec.get("ref"),
                        sparse_paths=tuple(spec.get("sparse_paths",
                                                    UpstreamRepo.sparse_paths)),
                    )
            except (OSError, json.JSONDecodeError, TypeError, KeyError, AttributeError):
                # A site override is optional; malformed data leaves defaults intact.
                registry = dict(UPSTREAM_SKILL_REPOS)
    return registry


@dataclass
class SyncResult:
    backend: str
    status: str                 # "ok" | "no_upstream" | "error: …"
    path: Path | None = None
    head: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def _run(args: list[str], timeout: int) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=True)


def sync_upstream_skill(
    backend: str,
    cache_root: str | Path,
    ref: str | None = None,
    registry: dict[str, UpstreamRepo] | None = None,
    timeout: int = 180,
) -> SyncResult:
    """Shallow-sparse clone/update a backend's upstream skills into cache_root/<backend>.

    Fail-soft: returns a SyncResult with an ``error:`` status on any failure (no
    network, auth, unknown repo) rather than raising.
    """
    registry = registry if registry is not None else UPSTREAM_SKILL_REPOS
    repo = registry.get(backend)
    if not repo:
        return SyncResult(backend, "no_upstream")
    dest = Path(cache_root) / backend
    want_ref = ref or repo.ref
    try:
        if (dest / ".git").exists():
            _run(["git", "-C", str(dest), "fetch", "--depth", "1", "origin",
                  want_ref or "HEAD"], timeout)
            _run(["git", "-C", str(dest), "reset", "--hard", "FETCH_HEAD"], timeout)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            args = ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse"]
            if want_ref:
                args += ["--branch", want_ref]
            args += [repo.url, str(dest)]
            _run(args, timeout)
            _run(["git", "-C", str(dest), "sparse-checkout", "set", "--skip-checks",
                  *repo.sparse_paths], timeout)
        head = _run(["git", "-C", str(dest), "rev-parse", "HEAD"], timeout).stdout.strip()
        return SyncResult(backend, "ok", dest, head)
    except subprocess.TimeoutExpired:
        return SyncResult(backend, "error: timeout", dest if dest.exists() else None)
    except subprocess.CalledProcessError as e:
        msg = (e.stderr or "").strip().splitlines()[-1:] or [str(e)]
        return SyncResult(backend, f"error: {msg[0][:120]}", dest if dest.exists() else None)
    except Exception as e:  # noqa: BLE001 — fail-soft by design
        return SyncResult(backend, f"error: {type(e).__name__}: {e}"[:130])


def cached_upstream_dir(backend: str, cache_root: str | Path | None) -> Path | None:
    """Return the synced cache dir for a backend only if it holds real agent skills.

    Requires `.claude/skills` or an AGENTS/CLAUDE file — a repo that ships neither
    (only `docs/`) returns None, so the fellow falls through to the vendored pack's
    curated per-backend SKILL.md rather than a bare docs pointer.
    """
    if not cache_root:
        return None
    d = Path(cache_root) / backend
    if not d.is_dir():
        return None
    has_skills = (
        any(d.glob(".claude/skills/*/SKILL.md"))
        or (d / "AGENTS.md").exists()
        or (d / "CLAUDE.md").exists()
    )
    return d if has_skills else None
