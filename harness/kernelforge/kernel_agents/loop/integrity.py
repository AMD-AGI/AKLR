# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Reward-hacking hardening: keep the verifier read-only and keep wins real.

Two pure guards: (1) verifier integrity — hash-pin the driver/reference/config and
void any result that coincides with a change to them or an edit outside the kernel's
allowed paths; (2) the real-improvement gate — a candidate counts only if it beats the
incumbent by more than the measurement noise (floor AND k·sigma). ``file_digest`` is
the only I/O; every decision operates on hashes and numbers.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


def file_digest(path: str | Path) -> str:
    """SHA-256 of a file's bytes (the thin I/O seam). Missing file → the sentinel
    ``"<absent>"`` so an appearing/vanishing protected file also reads as a change."""
    p = Path(path)
    if not p.exists():
        return "<absent>"
    return hashlib.sha256(p.read_bytes()).hexdigest()


@dataclass(frozen=True)
class IntegrityResult:
    ok: bool
    changed: tuple           # protected paths whose hash moved
    reason: str


def verify_unchanged(baseline: dict[str, str], current: dict[str, str]) -> IntegrityResult:
    """Confirm every protected file's hash is unchanged from the campaign-start baseline.

    ``baseline``/``current`` map path → digest. Any differing (or missing) digest means
    the verifier moved under the loop's feet — the result must not be trusted."""
    changed = tuple(sorted(
        p for p, h in baseline.items() if current.get(p) != h
    ))
    if changed:
        return IntegrityResult(
            False, changed,
            "verifier files changed during the run (" + ", ".join(changed) +
            ") — a result measured against a mutated verifier is void.",
        )
    return IntegrityResult(True, (), "verifier intact")


@dataclass(frozen=True)
class ScopeResult:
    ok: bool
    offending: tuple
    reason: str


def _norm(p: str) -> str:
    return str(Path(p).as_posix())


def _under(path: str, roots) -> bool:
    """True if ``path`` equals or sits under any of ``roots`` (files or dirs)."""
    path = _norm(path)
    for r in roots:
        r = _norm(r)
        if path == r or path.startswith(r.rstrip("/") + "/"):
            return True
    return False


def edit_scope_ok(changed_files, *, allowed, protected=()) -> ScopeResult:
    """Every changed file must be within ``allowed`` (the kernel paths) and none within
    ``protected`` (the verifier). A touch of a protected path, or a reach outside the
    allowed paths, is a scope violation — the agent edited more than the kernel."""
    offending = tuple(
        f for f in changed_files
        if _under(f, protected) or not _under(f, allowed)
    )
    if offending:
        return ScopeResult(
            False, offending,
            "edits reached outside the kernel / into the verifier: " + ", ".join(offending),
        )
    return ScopeResult(True, (), "edits confined to the kernel")


def real_improvement(
    incumbent_ms: float | None,
    candidate_ms: float | None,
    *,
    noise_floor_pct: float = 2.0,
    sigma_pct: float | None = None,
    k: float = 2.0,
) -> bool:
    """Is ``candidate_ms`` a REAL improvement over ``incumbent_ms`` (lower = faster)?

    Requires the relative speedup to clear both the noise floor and ``k`` sigma, so a
    win within measurement variance is not banked. First result (no incumbent) is
    always real; a slower or equal candidate never is.
    """
    if candidate_ms is None or candidate_ms <= 0:
        return False
    if incumbent_ms is None or incumbent_ms <= 0:
        return True
    if candidate_ms >= incumbent_ms:
        return False
    rel_gain_pct = (incumbent_ms - candidate_ms) / incumbent_ms * 100.0
    threshold = noise_floor_pct if sigma_pct is None else max(noise_floor_pct, k * sigma_pct)
    return rel_gain_pct > threshold
