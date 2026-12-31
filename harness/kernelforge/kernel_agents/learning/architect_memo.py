# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Architect strategy memo — read past experiments, emit a dispatch hint.

Closes the gap the risk reviewer flagged in the Cross-Agent Design
Review audit: the architect agent has no proactive way to consult
prior campaigns when proposing a strategy. This module produces a
one-shot prose memo from `experiments/*.json` history + the tuning DB,
intended to land in either the orchestrator's system prompt or the
architect's task prompt at dispatch time.

Why this exists instead of the bigger coordinator-protocol plan:
campaigns rarely fail because fellows can't message each other —
they fail because the architect proposes a strategy without seeing
that the same operation already plateaued on backend X at Y ms last
month. A memo solves the actual pain with read-only file access and
zero new tool surface.

The memo is intentionally short (≤ ~30 lines of prose). Anything
richer belongs in the tuning DB or a postmortem doc, not the dispatch
prompt — long memos blow the orchestrator's context budget and the
LLM reads the first 3 bullets anyway.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kernel_agents.tracker.schema import Experiment


def _load_experiments(experiments_dir: Path) -> list[Experiment]:
    """Load all Experiment JSON files from disk.

    Silently skips files that fail to parse — a malformed experiment
    log should never break a fresh campaign's dispatch.
    """
    if not experiments_dir.exists():
        return []
    experiments: list[Experiment] = []
    for p in sorted(experiments_dir.glob("*.json")):
        try:
            data = json.loads(p.read_text())
            experiments.append(Experiment.from_dict(data))
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
    return experiments


def _relevant_experiments(
    experiments: list[Experiment],
    operation: str,
    max_n: int = 5,
) -> tuple[list[Experiment], bool]:
    """Pick experiments most relevant to a new campaign for `operation`.

    Returns (experiments, exact_match). When `exact_match=True` the
    operation-name substring matched at least one experiment; otherwise
    the result is the most-recent fallback list (callers should label
    these differently — they're context, not direct matches).
    """
    if operation:
        op_lower = operation.lower()
        matched = [e for e in experiments if op_lower in e.task_id.lower()]
        if matched:
            return (
                sorted(matched, key=lambda e: e.created_at, reverse=True)[:max_n],
                True,
            )
    return (
        sorted(experiments, key=lambda e: e.created_at, reverse=True)[:max_n],
        False,
    )


def _format_experiment_line(e: Experiment) -> str:
    """One-line summary of a past experiment for the memo body."""
    best = e.best_iteration()
    status = (
        "GREEN" if e.is_gate_met()
        else "PLATEAUED" if e.is_plateaued()
        else "active"
    )
    speedup = e.speedup_vs_baseline()
    parts = [f"{e.task_id} [{e.backend or '?'}]"]
    if best and best.wall_ms is not None:
        parts.append(f"best={best.wall_ms:.3f}ms")
    if speedup:
        parts.append(f"speedup={speedup:.2f}x")
    parts.append(f"({len(e.iterations)} iters, {status})")
    return "  - " + ", ".join(parts)


def build_strategy_memo(
    operation: str,
    shape: dict[str, Any] | None,
    backends: list[str] | None,
    experiments_dir: Path | str,
    tuning_db_context: str | None = None,
    max_relevant: int = 5,
) -> str:
    """Produce a strategy memo for a new campaign.

    Args:
        operation: task.operation (e.g. "attention_backward", "moe_gemm")
        shape: task.shapes.primary — included verbatim if available
        backends: task.backends — the list the orchestrator may try
        experiments_dir: where to look for past Experiment JSON files
        tuning_db_context: optional string from
            ``TuningDatabase.context_for_task(...)`` to append; the caller
            knows whether the tuning DB has anything to say for this shape
        max_relevant: how many past experiments to enumerate

    Returns:
        Prose memo (≤ ~30 lines). Empty string if no signal is available
        — caller should suppress an empty-memo block in the prompt rather
        than inject a placeholder.
    """
    experiments = _load_experiments(Path(experiments_dir))
    relevant, exact_match = _relevant_experiments(
        experiments, operation, max_n=max_relevant
    )

    if not relevant and not tuning_db_context:
        return ""

    lines = ["## Strategy memo (read before dispatching fellows)"]
    lines.append(f"Operation: {operation or '(unspecified)'}")
    if shape:
        lines.append(f"Shape:     {shape}")
    if backends:
        lines.append(f"Backends in task: {backends}")
    lines.append("")

    if relevant:
        if exact_match:
            header = f"### Past campaigns ({len(relevant)} matching this operation)"
            hint_qualifier = "closest prior campaign"
        else:
            header = (
                f"### Past campaigns (no operation-name match — "
                f"showing {len(relevant)} most recent for general context)"
            )
            hint_qualifier = "most recent campaign (operation differed)"
        lines.append(header)
        for e in relevant:
            lines.append(_format_experiment_line(e))
        # Surface the one-line takeaway: which backend reached the best
        # measured wall_ms across these experiments. Only emit when
        # we have a real match — the fallback list is generic context,
        # not a defensible recommendation.
        if exact_match:
            bests = [(e, e.best_iteration()) for e in relevant]
            bests = [(e, b) for e, b in bests if b and b.wall_ms is not None]
            if bests:
                top_e, top_b = min(bests, key=lambda x: x[1].wall_ms)
                lines.append("")
                lines.append(
                    f"Recommendation hint: backend `{top_e.backend or '?'}` reached "
                    f"{top_b.wall_ms:.3f}ms on the {hint_qualifier} "
                    f"(`{top_e.task_id}`). Consider trying it first."
                )
    else:
        lines.append("### Past campaigns: none recorded for this operation")

    if tuning_db_context:
        lines.append("")
        lines.append(tuning_db_context)

    return "\n".join(lines)
