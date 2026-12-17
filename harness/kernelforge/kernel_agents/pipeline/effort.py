# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Per-run effort accounting.

Emit a compact effort dict — wall time, how many candidates were tried / kept / benched, and
LLM token+cost — so a run's cost is comparable across runs straight off the experiment
record, without external instrumentation.

Pure: takes the already-collected results + usage totals and returns a dict.
"""

from __future__ import annotations

from collections import Counter


def summarize_effort(results, llm_usage: dict | None, total_time_s: float) -> dict:
    """Build the effort summary for a finished run.

    Args:
        results: iterable of IterationResult (needs ``.kept`` bool and ``.wall_ms`` float|None).
        llm_usage: canonical UsageAccumulator totals (input_tokens/output_tokens/
            total_cost_usd/calls), or None/empty for a no-agent run.
        total_time_s: wall-clock seconds for the whole run.
    """
    results = list(results)
    n_proposals = len(results)
    n_candidates = sum(
        bool(getattr(r, "candidate_created", True)) for r in results
    )
    n_admitted = sum(
        bool(getattr(r, "candidate_created", True))
        and bool(getattr(r, "admission_passed", True))
        for r in results
    )
    n_kept = sum(1 for r in results if getattr(r, "kept", False))
    n_full_bench = sum(
        1 for result in results if getattr(result, "wall_ms", None) is not None
    )
    n_cheap_bench = sum(
        1 for result in results if getattr(result, "cheap_wall_ms", None) is not None
    )
    n_bench = sum(
        1
        for result in results
        if getattr(result, "wall_ms", None) is not None
        or getattr(result, "cheap_wall_ms", None) is not None
    )
    u = llm_usage or {}
    admission_outcomes = Counter(
        str(getattr(r, "admission_status", "admitted") or "admitted")
        for r in results
    )
    in_tok = int(u.get("input_tokens", 0) or 0)
    out_tok = int(u.get("output_tokens", 0) or 0)
    reasoning_tok = int(u.get("reasoning_output_tokens", 0) or 0)
    cached_tok = int(u.get("cache_read_input_tokens", 0) or 0)
    total_tok = in_tok + out_tok
    effort = {
        "wall_s": round(float(total_time_s), 1),
        "n_proposals": n_proposals,
        "n_candidates": n_candidates,
        "n_admitted": n_admitted,
        "n_admission_rejected": n_candidates - n_admitted,
        "n_kept": n_kept,
        # ACCEPT means a candidate retained after all host-owned gates. Keep
        # the legacy keys for compatibility with existing experiment readers.
        "n_accepted": n_kept,
        "n_reverted": n_candidates - n_kept,
        "n_bench": n_bench,
        "n_full_bench": n_full_bench,
        "n_cheap_bench": n_cheap_bench,
        "proposal_to_candidate_rate": (
            round(n_candidates / n_proposals, 4) if n_proposals else None
        ),
        "admission_rate": round(n_admitted / n_candidates, 4) if n_candidates else None,
        "keep_rate": round(n_kept / n_candidates, 4) if n_candidates else None,
        "keep_per_admitted": round(n_kept / n_admitted, 4) if n_admitted else None,
        "admission_outcomes": dict(sorted(admission_outcomes.items())),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "reasoning_output_tokens": reasoning_tok,
        "tokens": total_tok,
        "cached_input_tokens": cached_tok,
        "uncached_input_tokens": max(0, in_tok - cached_tok),
        "cached_input_fraction": round(cached_tok / in_tok, 4) if in_tok else None,
        "tokens_per_candidate": round(total_tok / n_candidates) if n_candidates else None,
        "tokens_per_admitted": round(total_tok / n_admitted) if n_admitted else None,
        "tokens_per_kept": round(total_tok / n_kept) if n_kept else None,
        "tokens_per_accept": round(total_tok / n_kept) if n_kept else None,
        "active_wall_s_per_accept": (
            round(float(total_time_s) / n_kept, 1) if n_kept else None
        ),
        "llm_calls": int(u.get("calls", 0) or 0),
        "cost_usd": round(float(u.get("total_cost_usd", 0.0) or 0.0), 4),
    }
    if u.get("cost_available") is False:
        effort["cost_available"] = False
    elif n_kept:
        effort["cost_per_kept_usd"] = round(effort["cost_usd"] / n_kept, 4)
        effort["cost_per_accept_usd"] = effort["cost_per_kept_usd"]
    return effort


def format_effort(effort: dict) -> str:
    """One-line human summary for the final report."""
    cost = (
        "cost unavailable"
        if effort.get("cost_available") is False
        else f"${effort['cost_usd']:.2f}"
    )
    per_accept = effort.get("tokens_per_accept")
    efficiency = (
        f", {per_accept:,} tok/ACCEPT"
        if per_accept is not None
        else ", no ACCEPT"
    )
    return (
        f"{effort['n_proposals']} proposals → {effort['n_candidates']} candidates "
        f"→ {effort['n_admitted']} admitted → {effort['n_bench']} benched "
        f"→ {effort['n_accepted']} accepted, "
        f"{effort['wall_s']/60:.1f} min, "
        f"{effort['tokens']:,} tok{efficiency}, {cost} "
        f"({effort['llm_calls']} calls)"
    )
