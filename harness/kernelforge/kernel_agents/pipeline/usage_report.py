# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Aggregate persisted loop and direct-run token/outcome ledgers."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


def load_usage_records(experiments_dir: str | Path) -> list[dict[str, Any]]:
    """Load each persisted run once; latest direct-run aliases are excluded."""
    root = Path(experiments_dir)
    records: list[dict[str, Any]] = []
    history = root / "direct-runs.jsonl"
    if history.exists():
        for line in history.read_text(errors="replace").splitlines():
            try:
                record = json.loads(line)
            except (TypeError, ValueError):
                continue
            if isinstance(record, dict) and (record.get("llm_usage") or {}).get("calls"):
                records.append(record)
    for path in root.glob("*.json"):
        if path.name.endswith((".run.json", ".roofline.json")):
            continue
        try:
            record = json.loads(path.read_text())
        except (OSError, TypeError, ValueError):
            continue
        if not isinstance(record, dict) or not (record.get("llm_usage") or {}).get("calls"):
            continue
        records.append(record)
    return records


def summarize_usage(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a token-to-outcome funnel from heterogeneous run records."""
    input_tokens = output_tokens = reasoning_tokens = cached_tokens = calls = 0
    proposals = candidates = admitted = benched = kept = 0
    active_wall_s = 0.0
    timed_accepts = 0
    cost = 0.0
    cost_available = True
    outcomes: Counter[str] = Counter()
    for record in records:
        usage = record.get("llm_usage") or {}
        effort = record.get("effort") or {}
        input_tokens += int(usage.get("input_tokens") or 0)
        output_tokens += int(usage.get("output_tokens") or 0)
        reasoning_tokens += int(usage.get("reasoning_output_tokens") or 0)
        cached_tokens += int(usage.get("cache_read_input_tokens") or 0)
        calls += int(usage.get("calls") or 0)
        if usage.get("cost_available") is False:
            cost_available = False
        else:
            cost += float(usage.get("total_cost_usd") or 0.0)
        outcome = str(record.get("outcome") or "loop")
        outcomes[outcome] += 1
        if outcome == "loop":
            loop_accepts = int(effort.get("n_accepted", effort.get("n_kept", 0)) or 0)
            kept += loop_accepts
            if effort.get("wall_s") is not None:
                active_wall_s += float(effort["wall_s"])
                timed_accepts += loop_accepts
            loop_candidates = int(effort.get("n_candidates") or 0)
            proposals += int(effort.get("n_proposals", loop_candidates) or 0)
            candidates += loop_candidates
            admitted += int(effort.get("n_admitted", loop_candidates) or 0)
            benched += int(effort.get("n_bench", loop_candidates) or 0)
        else:
            proposals += 1
            created = outcome not in {"agent_error", "no_change"}
            candidates += int(created)
            admitted += int(created and outcome not in {
                "duplicate_rejected",
                "patch_guard_failed",
                "rationale_rejected",
                "structural_required",
            })
            benched += int(outcome in {
                "accepted_best_cmd_failed",
                "performance_cmd_failed",
                "retained",
            })
            kept += int(outcome == "retained")
    total_tokens = input_tokens + output_tokens
    return {
        "runs": len(records),
        "calls": calls,
        "proposals": proposals,
        "candidates": candidates,
        "admitted": admitted,
        "admission_rejected": candidates - admitted,
        "benched": benched,
        "kept": kept,
        "accepted": kept,
        "keep_rate": round(kept / candidates, 4) if candidates else None,
        "keep_per_admitted": round(kept / admitted, 4) if admitted else None,
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_tokens,
        "uncached_input_tokens": max(0, input_tokens - cached_tokens),
        "cached_input_fraction": round(cached_tokens / input_tokens, 4) if input_tokens else None,
        "output_tokens": output_tokens,
        "reasoning_output_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
        "tokens_per_candidate": round(total_tokens / candidates) if candidates else None,
        "tokens_per_admitted": round(total_tokens / admitted) if admitted else None,
        "tokens_per_kept": round(total_tokens / kept) if kept else None,
        "tokens_per_accept": round(total_tokens / kept) if kept else None,
        "active_wall_s": round(active_wall_s, 1),
        "active_wall_s_per_accept": (
            round(active_wall_s / timed_accepts, 1) if timed_accepts else None
        ),
        "cost_usd": round(cost, 4) if cost_available else None,
        "cost_per_kept_usd": round(cost / kept, 4) if cost_available and kept else None,
        "outcomes": dict(sorted(outcomes.items())),
    }


def format_usage(summary: dict[str, Any]) -> str:
    """Render a compact report suitable for campaign status checks."""
    cache = summary.get("cached_input_fraction")
    accept_rate = summary.get("keep_rate")
    per_accept = summary.get("tokens_per_accept")
    time_per_accept = summary.get("active_wall_s_per_accept")
    cache_text = f"{cache * 100:.1f}%" if isinstance(cache, (int, float)) else "n/a"
    accept_text = (
        f"{accept_rate * 100:.1f}%"
        if isinstance(accept_rate, (int, float))
        else "n/a"
    )
    return (
        f"{summary['runs']} runs / {summary['calls']} calls; "
        f"{summary['total_tokens']:,} tokens "
        f"({cache_text} input cached); "
        f"{summary['proposals']} proposals → {summary['candidates']} candidates "
        f"→ {summary['admitted']} admitted → {summary['benched']} benched "
        f"→ {summary['accepted']} ACCEPT "
        f"({accept_text}); "
        + (
            f"{per_accept:,} tokens/ACCEPT"
            if per_accept is not None
            else "no ACCEPT yet"
        )
        + (
            f", {time_per_accept:.1f}s/ACCEPT"
            if isinstance(time_per_accept, (int, float))
            else ""
        )
    )
