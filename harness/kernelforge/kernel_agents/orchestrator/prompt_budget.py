# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Prompt-size controls for token-lean KernelForge runs."""

from __future__ import annotations

from typing import Any

_GENERIC_PROMPT_PATTERNS = (
    "optimize memory-bound",
    "optimize data movement",
    "make this faster",
    "improve performance",
)


def validate_first_principles_task_card(text: str) -> list[str]:
    """Return guardrail violations for a Forge first-principles task card."""
    errors: list[str] = []
    card = (text or "").strip()
    lower = card.lower()
    if not card:
        return ["task card is empty"]
    if len(card) > 5000:
        errors.append("task card is too long; keep it under 5000 chars")

    lever_lines = [
        line.strip()
        for line in card.splitlines()
        if "lever" in line.lower()
    ]
    if not lever_lines:
        errors.append("task card must name exactly one structural lever")
    elif len(lever_lines) > 1:
        errors.append(
            "task card must name one structural lever, not multiple lever lines"
        )

    if not any(word in lower for word in ("scope:", "shape", "seq", "tokens")):
        errors.append("task card must state workload scope/shapes")

    if not any(word in lower for word in ("reject:", "keep rule", "keep:")):
        errors.append("task card must state reject/keep criteria")

    if any(pattern in lower for pattern in _GENERIC_PROMPT_PATTERNS) and not any(
        word in lower for word in ("partial", "traffic", "lds", "hbm", "rows")
    ):
        errors.append("generic performance prompt is not allowed")

    return errors


def limit_text(text: str, *, label: str, max_chars: int) -> str:
    """Keep a prompt section bounded while preserving its start and latest tail."""
    if not text or max_chars <= 0 or len(text) <= max_chars:
        return text
    marker = (
        f"[{label} compacted by KernelForge lean mode: "
        f"{len(text)} chars -> {max_chars} char budget; middle omitted]\n"
    )
    budget = max(0, max_chars - len(marker) - 8)
    head = max(0, budget // 3)
    tail = max(0, budget - head)
    return f"{marker}{text[:head]}\n...\n{text[-tail:]}"


def apply_lean_prompt_budget(
    config: Any,
    *,
    program_md: str,
    pre_task_context: str,
    experiment_history: str = "",
) -> tuple[str, str, str]:
    """Return prompt sections after optional lean-mode compaction."""
    if not getattr(config, "lean_mode", False):
        return program_md, pre_task_context, experiment_history
    return (
        limit_text(
            program_md,
            label="program",
            max_chars=getattr(config, "lean_max_program_chars", 8000),
        ),
        limit_text(
            pre_task_context,
            label="prior knowledge",
            max_chars=getattr(config, "lean_max_context_chars", 4000),
        ),
        limit_text(
            experiment_history,
            label="recent iterations",
            max_chars=getattr(config, "lean_max_history_chars", 4000),
        ),
    )


def lean_policy_section(config: Any) -> str:
    if not getattr(config, "lean_mode", False):
        return ""
    return """\

## KernelForge lean-mode policy
- Optimize one kernel with one driver; avoid spawning extra backend/fellow work unless explicitly requested.
- Keep raw logs, traces, profiler JSON, build output, and large artifacts on disk; summarize only the small evidence needed for the next edit.
- Prefer CONTRACT/RESULT/current diff over rereading full TIMELINE/FINDINGS/raw logs.
- Keep every shell command quiet: target <=120 output lines, use `rg -n -m`, narrow `sed`
  ranges, `tail`, or JSON summaries; never dump whole logs, traces, generated code, or
  benchmark JSON to stdout.
- Do not run Docker, build, correctness, benchmark, PMC, or e2e commands inside the agent turn;
  KernelForge host runner performs deterministic validation after your patch.
- After two consecutive local edits without improvement, stop that lever.
  Switch to a structural change.
- When searching, exclude build/cache/profile/trace/fixture artifacts where practical.
"""


def production_quality_section() -> str:
    """Short, backend-neutral rules for maintainable production kernels."""
    return """\

## Production code quality
- Preserve local architecture and style. Touch only code required by the approved lever;
  do not mix formatting, renames, or cleanup from unrelated regions into the patch.
- Prefer the shortest coherent implementation, not the smallest line count. A justified
  dataflow rewrite is valid, but remove the superseded path, duplicate logic, and dead code.
- Keep abstraction boundaries intact. Do not widen visibility or change public APIs,
  tensor layouts, dispatch behavior, or numerical precision unless the task requires it.
- Keep control flow shallow and logical blocks separated. Use early guards in host code;
  keep hot kernel loops structured around the hardware dataflow.
- Name repeated or semantic hardware, layout, and specification values. Keep obvious
  one-off tile sizes inline when the DSL requires compile-time literals.
- Comment only non-obvious numerical, layout, synchronization, or hardware invariants.
  Explain why, not syntax. Do not add findings prose, performance claims, TODOs, or debug code.
- Avoid boolean parameters in new host APIs. Existing kernel constexpr booleans are allowed
  when they express compile-time specialization and match local convention.
- Before finishing, reread the diff for scope creep, duplication, unused code, unexplained
  constants, stale comments, and accidental precision or layout changes.
"""


BASE_AGENT_TOOLS: tuple[str, ...] = ("Read", "Edit", "Grep", "Glob", "Bash")


def lean_agent_tools(config: Any) -> list[str]:
    """Return the flat-agent tools allowed by the active execution policy."""
    tools = list(BASE_AGENT_TOOLS)
    if getattr(config, "lean_mode", False) and getattr(
        config, "lean_claude_disable_bash", False
    ):
        tools.remove("Bash")
    return tools


def tool_discipline_section(config: Any) -> str:
    """Describe the actual tool boundary presented to the model."""
    if "Bash" not in lean_agent_tools(config):
        return """\

## Tool usage
This loop grants Read, Edit, Grep, and Glob only. Build, correctness,
benchmarking, and PMC are run by the KernelForge host after the edit.
"""
    return """\

## Tool usage -- token discipline
Keep shell output below 120 lines. Use `rtk`, narrow `rg`/`sed` ranges, and
summaries; never dump full build logs, traces, generated code, or benchmark JSON.
"""


def fellow_reference_policy(config: Any, fellow_name: str, fellow_context: str) -> str:
    """Return fellow prompt material according to the active token policy."""
    if not fellow_context:
        return ""
    if getattr(config, "lean_mode", False) and not getattr(
        config, "lean_include_fellow_prompt", False
    ):
        return (
            f"\n## Backend Expertise ({fellow_name}) — lean summary\n"
            "Full fellow prompt omitted to save tokens. Use the explicit task "
            "contract, measured history, current kernel, and on-demand reads from "
            "the knowledge sources the program names (in AKLR, the "
            "kernel-optimization-book) instead of carrying a large static "
            "backend prompt every iteration.\n"
        )
    return (
        f"\n## Backend Expertise ({fellow_name}) — REFERENCE ONLY\n"
        "Use the tile/config/occupancy/numerical guidance below to choose "
        "your ONE edit. IMPORTANT: this loop exposes only "
        f"{'/'.join(lean_agent_tools(config))}. Do NOT call `build`, `test`, `bench`, `pmc`, or "
        "`registers` tools — they are unavailable here. The kernel build, "
        "correctness validation (SNR gate), and benchmarking are performed "
        "automatically by the loop after your edit; treat the fellow's "
        "build/test/bench/profile steps as background context, not actions "
        f"to perform.\n\n{fellow_context}"
    )
