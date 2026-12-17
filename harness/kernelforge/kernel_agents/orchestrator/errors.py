# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Classify and surface Claude Agent SDK error results.

Under high concurrency, the SDK can surface a failure opaquely as ``Claude Code returned an
error result: success`` — a swallowed usage/rate-limit failure (the SDK sets ``is_error=True``
while the ``subtype`` stays ``"success"``). Silently treating that as success wastes the whole run.

This module maps an SDK result to a typed error so the caller can (a) surface the *real*
cause and (b) back off and retry transient classes instead of counting a dead iteration.
Pure and dependency-free — no SDK import, no sleeping — so it unit-tests without a live LLM.
"""

from __future__ import annotations

from enum import Enum


class SDKErrorKind(str, Enum):
    NONE = "none"              # not an error
    RATE_LIMIT = "rate_limit"  # transient — back off and retry
    USAGE_LIMIT = "usage_limit"  # account/quota exhausted — retry may help after a wait
    AUTH = "auth"             # credential/expired token — NOT retryable without action
    TRANSPORT = "transport"    # network/5xx/timeout — transient, retry
    UNKNOWN = "unknown"        # is_error but unrecognized — surface, retry conservatively


# Substrings (lowercased) that identify each class in the SDK result text.
_SIGNATURES: list[tuple[SDKErrorKind, tuple[str, ...]]] = [
    (SDKErrorKind.RATE_LIMIT, ("rate limit", "rate_limit", "429", "too many requests",
                               "overloaded", "529")),
    (SDKErrorKind.USAGE_LIMIT, ("usage limit", "usage_limit", "quota", "credit balance",
                                "insufficient", "billing")),
    (SDKErrorKind.AUTH, ("authentication", "unauthorized", "401", "invalid api key",
                         "expired", "oauth", "credentials", "not logged in", "logged in",
                         "please run /login", "/login")),
    (SDKErrorKind.TRANSPORT, ("timeout", "timed out", "connection", "econnreset",
                              "network", "500", "502", "503", "504", "bad gateway")),
]

# Kinds worth retrying with backoff (auth is not — it needs human action).
_RETRYABLE = {SDKErrorKind.RATE_LIMIT, SDKErrorKind.USAGE_LIMIT,
              SDKErrorKind.TRANSPORT, SDKErrorKind.UNKNOWN}


def classify_sdk_result(is_error: bool, subtype: str | None, text: str | None) -> SDKErrorKind:
    """Map an SDK ResultMessage to an error kind.

    Crucially, ``is_error=True`` is an error EVEN when ``subtype == "success"`` — that exact
    combination is the swallowed-failure case. When no signature matches, an errored result
    is UNKNOWN (never NONE), so it is surfaced rather than lost.
    """
    if not is_error:
        return SDKErrorKind.NONE
    hay = f"{subtype or ''} {text or ''}".lower()
    for kind, needles in _SIGNATURES:
        if any(n in hay for n in needles):
            return kind
    return SDKErrorKind.UNKNOWN


def is_retryable(kind: SDKErrorKind) -> bool:
    return kind in _RETRYABLE


def backoff_seconds(attempt: int, *, base: float = 5.0, factor: float = 2.0,
                    cap: float = 120.0) -> float:
    """Deterministic exponential backoff for retry ``attempt`` (0-indexed): base*factor**n,
    clamped to ``cap``. No jitter (kept deterministic for tests; callers may add their own)."""
    attempt = max(attempt, 0)
    return min(cap, base * (factor ** attempt))


class SDKResultError(RuntimeError):
    """A classified SDK error result. Carries the ``kind`` and whether it's retryable."""

    def __init__(self, kind: SDKErrorKind, message: str = ""):
        self.kind = kind
        self.retryable = is_retryable(kind)
        super().__init__(f"[{kind.value}] {message}".strip())


def error_for(is_error: bool, subtype: str | None, text: str | None) -> SDKResultError | None:
    """Return a typed error for an errored SDK result, or None when it isn't an error."""
    kind = classify_sdk_result(is_error, subtype, text)
    if kind is SDKErrorKind.NONE:
        return None
    return SDKResultError(kind, (text or subtype or "").strip()[:200])
