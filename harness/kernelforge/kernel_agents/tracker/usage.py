# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""LLM token-usage accumulation for autonomous loop runs.

The claude-agent-sdk emits a terminal ``ResultMessage`` per ``query()`` whose
``usage`` dict (OpenAI/Anthropic shape) and ``total_cost_usd`` describe that
session's token spend. The autonomous loop issues one or more queries per
iteration (``make_agent_fn`` = one; the trio = several), so summing the
per-query ``ResultMessage`` totals across a run yields the run's total LLM
spend.

:class:`UsageAccumulator` folds those messages, or a provider JSON usage
record, into canonical counters so token spend can be persisted without callers
having to understand provider-specific message types. Providers that omit USD
cost are marked explicitly instead of being reported as free.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# Canonical counters shared by the provider adapters. Reasoning output is a
# diagnostic subset of output_tokens, not an additional billable total.
_TOKEN_KEYS: tuple[str, ...] = (
    "input_tokens",
    "output_tokens",
    # Codex reports this as a subset of output_tokens. Keep it for diagnosis;
    # effort totals must not add it a second time.
    "reasoning_output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)


def _int_or_zero(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


class UsageAccumulator:
    """Sum LLM token usage + cost across a run's ``ResultMessage`` stream.

    Pass an instance to ``make_agent_fn`` / ``make_trio_agent_fn`` (which call
    :meth:`add_from_message` for every SDK message) and to
    :meth:`IterationLoop.run`, which persists :meth:`totals` onto the
    experiment when the run finishes. Cheap and dependency-free so it never
    perturbs the agent path.
    """

    def __init__(self) -> None:
        self.input_tokens = 0
        self.output_tokens = 0
        self.reasoning_output_tokens = 0
        self.cache_creation_input_tokens = 0
        self.cache_read_input_tokens = 0
        self.total_cost_usd = 0.0
        self.calls = 0
        self._cost_available = True
        self.call_records: list[dict[str, Any]] = []

    def add_from_message(self, message: Any) -> bool:
        """Fold one SDK message's usage into the running totals.

        Only the terminal ``ResultMessage`` carries ``total_cost_usd`` (the
        per-query session rollup); ``AssistantMessage`` also exposes ``usage``
        but counting it as well would double-bill, so we gate on the presence
        of ``total_cost_usd`` to count each query exactly once. Returns ``True``
        when the message was a counted result, ``False`` otherwise. Never
        raises — a malformed usage payload degrades to a best-effort partial
        add so the agent loop is never broken by accounting.
        """
        if not hasattr(message, "total_cost_usd"):
            return False
        usage = getattr(message, "usage", None)
        if isinstance(usage, dict):
            for key in _TOKEN_KEYS:
                try:
                    setattr(self, key, getattr(self, key) + int(usage.get(key) or 0))
                except (TypeError, ValueError):
                    pass
        cost = getattr(message, "total_cost_usd", None)
        if cost is not None:
            try:
                self.total_cost_usd += float(cost)
            except (TypeError, ValueError):
                pass
        self.calls += 1
        return True

    def add_usage(
        self,
        usage: Mapping[str, Any] | None,
        *,
        total_cost_usd: float | None = None,
        label: str = "",
        wall_s: float | None = None,
        command_count: int | None = None,
        knowledge_read_count: int | None = None,
    ) -> bool:
        """Fold a provider JSON usage record into the canonical counters."""
        if not isinstance(usage, Mapping):
            return False
        normalized = dict(usage)
        normalized.setdefault(
            "cache_read_input_tokens",
            normalized.get("cached_input_tokens", 0),
        )
        for key in _TOKEN_KEYS:
            try:
                setattr(self, key, getattr(self, key) + int(normalized.get(key) or 0))
            except (TypeError, ValueError):
                pass
        if total_cost_usd is None:
            self._cost_available = False
        else:
            try:
                self.total_cost_usd += float(total_cost_usd)
            except (TypeError, ValueError):
                self._cost_available = False
        self.calls += 1
        if label:
            record = {
                "label": label,
                "input_tokens": _int_or_zero(normalized.get("input_tokens")),
                "output_tokens": _int_or_zero(normalized.get("output_tokens")),
                "reasoning_output_tokens": _int_or_zero(
                    normalized.get("reasoning_output_tokens")
                ),
                "cache_read_input_tokens": _int_or_zero(
                    normalized.get(
                        "cache_read_input_tokens",
                        normalized.get("cached_input_tokens", 0),
                    )
                ),
            }
            if wall_s is not None:
                record["wall_s"] = round(max(0.0, float(wall_s)), 3)
            if command_count is not None:
                record["command_count"] = max(0, int(command_count))
            if knowledge_read_count is not None:
                record["knowledge_read_count"] = max(
                    0, int(knowledge_read_count)
                )
            self.call_records.append(record)
        return True

    def totals(self) -> dict[str, Any]:
        """Return the accumulated usage as a plain JSON-serialisable dict.

        ``calls`` is the number of counted ``ResultMessage``s; ``calls == 0``
        means no LLM call was observed (callers should treat that as "no usage"
        rather than "zero spend").
        """
        totals = {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_output_tokens": self.reasoning_output_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "calls": self.calls,
        }
        if not self._cost_available:
            totals["cost_available"] = False
        if self.call_records:
            totals["call_records"] = list(self.call_records)
        return totals

    def __bool__(self) -> bool:
        """Truthy once at least one LLM call has been counted."""
        return self.calls > 0


__all__ = ["UsageAccumulator"]
