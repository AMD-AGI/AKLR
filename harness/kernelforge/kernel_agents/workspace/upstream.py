# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Report whether a campaign checkout is stale against an upstream ref.

Mutation belongs in an explicit user workflow or in a throwaway worktree. This
module deliberately does not checkout, merge, or reset branches.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path


def _git(workspace: str | Path, *args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=str(workspace),
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )


def split_ref(ref: str, remotes: set[str] | None = None) -> tuple[str | None, str]:
    """``origin/main`` -> (``origin``, ``main``); a local ``feature/x`` has no remote.

    With ``remotes`` given, only a configured remote name counts as a remote prefix.
    """
    remote, sep, branch = ref.partition("/")
    if not (sep and branch):
        return None, ref
    if remotes is not None and remote not in remotes:
        return None, ref
    return remote, branch


@dataclass
class UpstreamStatus:
    ref: str
    fetched: bool = False
    resolved: bool = False
    behind: int | None = None
    message: str = ""

    def to_dict(self) -> dict:
        return {
            "ref": self.ref,
            "fetched": self.fetched,
            "resolved": self.resolved,
            "behind": self.behind,
            "message": self.message,
        }


def upstream_status(workspace: str | Path, ref: str, *, fetch: bool = True) -> UpstreamStatus:
    """Fetch ``ref`` (when it names a remote) and count upstream commits missing from HEAD."""
    status = UpstreamStatus(ref=ref)
    remotes = set(_git(workspace, "remote").stdout.split())
    remote, branch = split_ref(ref, remotes)
    if fetch and remote:
        try:
            # An explicit refspec updates refs/remotes/<remote>/<branch> even in
            # single-branch clones or with a narrowed fetch refspec.
            refspec = f"+refs/heads/{branch}:refs/remotes/{remote}/{branch}"
            proc = _git(workspace, "fetch", "--quiet", remote, refspec, timeout=300)
        except subprocess.TimeoutExpired:
            status.message = f"git fetch {remote} {branch} timed out"
        else:
            status.fetched = proc.returncode == 0
            if not status.fetched:
                status.message = f"git fetch {remote} {branch} failed: {proc.stderr.strip()[-200:]}"
    if _git(workspace, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}").returncode != 0:
        status.message = status.message or f"upstream ref {ref!r} does not resolve"
        return status
    status.resolved = True
    count = _git(workspace, "rev-list", "--count", f"HEAD..{ref}")
    if count.returncode == 0 and count.stdout.strip().isdigit():
        status.behind = int(count.stdout.strip())
    return status


__all__ = [
    "UpstreamStatus",
    "split_ref",
    "upstream_status",
]
