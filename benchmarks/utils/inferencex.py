# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The InferenceX checkout every benchmark's client comes from (benchmarks/inferencex.yaml), and a clean sparse
checkout of it."""

from __future__ import annotations

import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import yaml

PIN = Path(__file__).resolve().parents[1] / "inferencex.yaml"


def client(path: Path = PIN) -> dict[str, str]:
    """The pinned InferenceX checkout, {repo, sha}, that e2e_perf, AgentX, mono and accuracy all run their client
    from."""
    pin = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not (
        isinstance(pin, dict)
        and set(pin) == {"repo", "sha"}
        and isinstance(pin["repo"], str)
        and re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", pin["repo"])
        and isinstance(pin["sha"], str)
        and re.fullmatch(r"[0-9a-f]{40}", pin["sha"])
    ):
        raise ValueError(f"{path} needs exactly repo (owner/name) and sha (a 40-hex commit)")
    return {"repo": pin["repo"], "sha": pin["sha"]}


class FetchError(Exception):
    pass


def git(argv: list[str], cwd: Path) -> str:
    done = subprocess.run(["git", *argv], cwd=cwd, capture_output=True, text=True, timeout=300, check=False)
    if done.returncode:
        raise FetchError(f"git {shlex.join(argv)} failed: {done.stderr.strip()[-400:]}")
    return done.stdout


def fetch(
    repo: str,
    sha: str,
    dst: Path,
    sparse: tuple[str, ...],
    marker: str,
    retries: tuple[int, ...] = (15, 30, 60),
) -> Path:
    """Return dst, a clean checkout of sparse at sha; a cached one is reused when it holds marker."""
    if (dst / ".git").is_dir():
        try:
            clean = not git(["status", "--porcelain", "--untracked-files=all"], dst).strip()
            if git(["rev-parse", "HEAD^{commit}"], dst).strip() == sha and clean and (dst / marker).exists():
                return dst
        except (FetchError, subprocess.TimeoutExpired):
            pass
    error = None
    for delay in (0, *retries):
        time.sleep(delay)
        shutil.rmtree(dst, ignore_errors=True)
        dst.mkdir(parents=True)
        try:
            git(["init", "-q"], dst)
            git(["remote", "add", "origin", f"https://github.com/{repo}.git"], dst)
            git(["fetch", "-q", "--depth=1", "--filter=blob:none", "origin", sha], dst)
            git(["sparse-checkout", "set", "--no-cone", *sparse], dst)
            git(["checkout", "-q", "--detach", "FETCH_HEAD"], dst)
            return dst
        except (FetchError, subprocess.TimeoutExpired) as failure:
            error = failure
    raise FetchError(f"fetching {repo}@{sha} failed after {len(retries) + 1} attempts: {error}")
