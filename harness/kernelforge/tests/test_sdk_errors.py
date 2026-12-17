# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for SDK error classification, backoff, and retry.

An is_error result with subtype "success" (the SDK sets is_error=True while subtype stays
"success") must be surfaced as a typed error and, when transient, retried with backoff —
never mistaken for a successful no-op.
"""

from __future__ import annotations

import asyncio
import types

import pytest

from kernel_agents.orchestrator.errors import (
    SDKErrorKind,
    SDKResultError,
    backoff_seconds,
    classify_sdk_result,
    error_for,
    is_retryable,
)


async def _noop_sleep(*_a, **_k):
    return None


def test_not_an_error_is_none():
    assert classify_sdk_result(False, "success", "all good") is SDKErrorKind.NONE
    assert error_for(False, "success", "") is None


def test_is_error_with_success_subtype_is_surfaced():
    # an is_error result with subtype "success" must not be treated as NONE
    k = classify_sdk_result(True, "success", "")
    assert k is SDKErrorKind.UNKNOWN
    err = error_for(True, "success", "")
    assert isinstance(err, SDKResultError) and err.kind is SDKErrorKind.UNKNOWN


def test_rate_limit_classified_and_retryable():
    k = classify_sdk_result(True, "success", "API error: 429 rate limit exceeded")
    assert k is SDKErrorKind.RATE_LIMIT and is_retryable(k)


def test_usage_limit_classified():
    assert classify_sdk_result(True, "error", "credit balance too low") is SDKErrorKind.USAGE_LIMIT


def test_auth_classified_not_retryable():
    k = classify_sdk_result(True, "error", "401 Unauthorized: invalid api key")
    assert k is SDKErrorKind.AUTH and not is_retryable(k)
    assert SDKResultError(k).retryable is False


def test_not_logged_in_is_auth_not_retried():
    # "Not logged in · Please run /login" must be AUTH (retrying is futile).
    k = classify_sdk_result(True, "unknown", "Not logged in · Please run /login")
    assert k is SDKErrorKind.AUTH and not is_retryable(k)


def test_transport_classified_and_retryable():
    k = classify_sdk_result(True, "error", "connection timed out (503 bad gateway)")
    assert k is SDKErrorKind.TRANSPORT and is_retryable(k)


def test_backoff_is_monotonic_capped_and_based():
    assert backoff_seconds(0, base=5, factor=2, cap=120) == 5
    assert backoff_seconds(1, base=5, factor=2, cap=120) == 10
    assert backoff_seconds(2, base=5, factor=2, cap=120) == 20
    assert backoff_seconds(10, base=5, factor=2, cap=120) == 120   # capped
    assert backoff_seconds(-3, base=5) == 5                        # negative clamps to 0


def test_error_message_includes_kind_and_cause():
    err = SDKResultError(SDKErrorKind.RATE_LIMIT, "429 too many requests")
    assert "rate_limit" in str(err) and "429" in str(err)


# ── retry loop (the runner method, exercised against a fake self, no real sleeping) ──

def _make_fake_loop(max_retries=3):
    from kernel_agents.loop.runner import IterationLoop
    fake = types.SimpleNamespace(
        ic=types.SimpleNamespace(kernel_file="/k.py", max_agent_retries=max_retries),
    )
    # bind the unbound coroutine method to our fake self
    fake._agent_with_backoff = IterationLoop._agent_with_backoff.__get__(fake, IterationLoop)
    return fake


def test_retry_recovers_after_transient(monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", _noop_sleep)
    calls = {"n": 0}

    async def flaky(_kernel, _history):
        calls["n"] += 1
        if calls["n"] < 3:
            raise SDKResultError(SDKErrorKind.RATE_LIMIT, "429")
        return "recovered"

    fake = _make_fake_loop(max_retries=3)
    out = asyncio.run(fake._agent_with_backoff(flaky, "h"))
    assert out == "recovered" and calls["n"] == 3


def test_auth_error_not_retried(monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", _noop_sleep)
    calls = {"n": 0}

    async def auth_fail(_kernel, _history):
        calls["n"] += 1
        raise SDKResultError(SDKErrorKind.AUTH, "401")

    fake = _make_fake_loop(max_retries=3)
    with pytest.raises(SDKResultError):
        asyncio.run(fake._agent_with_backoff(auth_fail, "h"))
    assert calls["n"] == 1   # never retried


def test_gives_up_after_max_retries(monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", _noop_sleep)
    calls = {"n": 0}

    async def always_429(_kernel, _history):
        calls["n"] += 1
        raise SDKResultError(SDKErrorKind.RATE_LIMIT, "429")

    fake = _make_fake_loop(max_retries=2)
    with pytest.raises(SDKResultError):
        asyncio.run(fake._agent_with_backoff(always_429, "h"))
    assert calls["n"] == 3   # initial + 2 retries


def test_codex_agent_lifecycle_is_bounded_by_iteration_budget(monkeypatch):
    from kernel_agents.loop.runner import IterationLoop

    captured = {}

    async def fake_backoff(agent_fn, history):
        return "done"

    async def fake_wait_for(awaitable, timeout):
        captured["timeout"] = timeout
        return await awaitable

    fake = types.SimpleNamespace(
        config=types.SimpleNamespace(provider="codex"),
        ic=types.SimpleNamespace(time_per_iteration_sec=30),
        _time_remaining=lambda: 12,
        _agent_with_backoff=fake_backoff,
    )
    fake._agent_for_iteration = IterationLoop._agent_for_iteration.__get__(
        fake, IterationLoop)
    monkeypatch.setattr(asyncio, "wait_for", fake_wait_for)

    result = asyncio.run(fake._agent_for_iteration(lambda *_: None, "history"))

    assert result == "done"
    assert captured["timeout"] == 12.0


def test_claude_agent_lifecycle_is_bounded_by_iteration_budget(monkeypatch):
    from kernel_agents.loop.runner import IterationLoop

    async def fake_backoff(agent_fn, history):
        return "legacy"

    captured = {}

    async def fake_wait_for(awaitable, timeout):
        captured["timeout"] = timeout
        return await awaitable

    fake = types.SimpleNamespace(
        config=types.SimpleNamespace(provider="claude"),
        ic=types.SimpleNamespace(time_per_iteration_sec=30),
        _time_remaining=lambda: 12,
        _agent_with_backoff=fake_backoff,
    )
    fake._agent_for_iteration = IterationLoop._agent_for_iteration.__get__(
        fake, IterationLoop)
    monkeypatch.setattr(asyncio, "wait_for", fake_wait_for)

    result = asyncio.run(fake._agent_for_iteration(lambda *_: None, "history"))

    assert result == "legacy"
    assert captured["timeout"] == 12.0
