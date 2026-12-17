# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Program.md generator — Karpathy's instruction document pattern.

A program.md is a markdown file that tells an agent:
  - What file to modify
  - What metrics matter
  - What constraints exist
  - What strategies to try
  - What to avoid

The agent reads this before each iteration to stay focused.
This module generates program.md from task YAML + knowledge base.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from kernel_agents.knowledge import build_knowledge_index


def _render_task_list(title: str, values: object) -> str:
    """Render an optional task-level instruction list without dropping it."""
    if not isinstance(values, list) or not values:
        return ""
    body = "".join(f"- {value}\n" for value in values)
    return f"\n## {title}\n\n{body}"


def _render_task_mapping(title: str, values: object) -> str:
    """Render optional structured evidence/measurement fields for the agent."""
    if not isinstance(values, dict) or not values:
        return ""
    body = "".join(f"- **{key}**: {value}\n" for key, value in values.items())
    return f"\n## {title}\n\n{body}"


def generate_program_md(
    task_yaml: str,
    knowledge_dir: str | Path | None = None,
    pre_task_context: str = "",
) -> str:
    """Generate a program.md instruction document from a task definition.

    This document is injected into the agent's context at each iteration,
    giving it focused instructions + accumulated knowledge.

    Args:
        task_yaml: YAML task definition string.
        knowledge_dir: Path to the knowledge_base directory.
        pre_task_context: Extra context (precedents, task notes) for the agent.
    """
    task = yaml.safe_load(task_yaml)

    # Inject the KB *index* (one line per file — path, size, title), not full
    # content. The agent Reads specific files on demand. Inlining full content
    # blows past the agent subprocess arg limit once large playbooks are present.
    backends = task.get("backends", [])
    backend_knowledge = ""
    for backend in backends:
        kb = build_knowledge_index(backend, knowledge_dir)
        if kb:
            backend_knowledge += f"\n\n## {backend.upper()} Knowledge\n\n{kb}"

    constraints = task.get("constraints", [])
    constraints_section = ""
    if constraints:
        constraints_section = "\n## Constraints (DO NOT violate)\n\n"
        for c in constraints:
            constraints_section += f"- {c}\n"

    phases = task.get("phases", {})
    phases_section = ""
    if phases:
        phases_section = "\n## Development Phases\n\n"
        for name, phase in phases.items():
            desc = phase.get("description", "")
            gate = phase.get("gate", "")
            notes = phase.get("notes", "")
            phases_section += f"### Phase {name}: {desc}\n"
            if gate:
                phases_section += f"- **Gate**: {gate}\n"
            if notes:
                phases_section += f"- **Notes**: {notes}\n"
            phases_section += "\n"

    targets = task.get("targets", {})
    target_section = ""
    if targets:
        target_section = "\n## Success Metrics\n\n"
        for k, v in targets.items():
            target_section += f"- **{k}**: {v}\n"

    shapes = task.get("shapes", {})
    primary = shapes.get("primary", {})
    shape_section = f"\n## Target Shape\n\n```\n{yaml.dump(primary, default_flow_style=False)}```\n"

    # These fields carry campaign-specific evidence and hard steering.  They
    # used to be silently discarded even though they were present in the task
    # YAML, allowing loop/trio agents to repeat rejected candidates or ignore a
    # required control experiment.
    evidence_section = _render_task_mapping(
        "Current Evidence (MUST ground the plan)", task.get("current_evidence")
    )
    required_strategy_section = _render_task_list(
        "Required Strategy (MUST follow)", task.get("required_strategy")
    )
    do_not_repeat_section = _render_task_list(
        "Do Not Repeat (hard exclusions)", task.get("do_not_repeat")
    )
    measurement_section = _render_task_mapping(
        "Measurement Contract (MUST follow)", task.get("measurement_contract")
    )

    return f"""\
# Program: {task.get('task_id', 'kernel optimization')}

{task.get('description', '')}

**Operation**: {task.get('operation', 'unknown')}
**dtype**: {task.get('dtype', 'bf16')}
**GPU**: {task.get('gpu_target', 'gfx950')}
**Backends**: {', '.join(backends)}
{target_section}
{shape_section}
{constraints_section}
{evidence_section}
{required_strategy_section}
{do_not_repeat_section}
{measurement_section}
## Modification Rules

1. Modify ONLY the kernel file — do not touch test drivers or infrastructure
2. Make ONE logical change per iteration
3. Every change must have a clear hypothesis ("I expect this to improve X because Y")
4. If you don't know what to try, read the PMC counters first

## Optimization Strategy Priority

1. **Occupancy** — Are we at occupancy=2? If not, reduce register pressure first.
2. **Memory** — Is wait/MFMA > 10? Optimize data movement (prefetch, LDS layout).
3. **Compute** — Is wait/MFMA < 5? We're compute-bound. Wider tiles or better MFMA usage.
4. **Module-level** — Kernel at hardware limit? Look for overhead outside the kernel.

## What NOT to Do

- Do NOT change multiple variables at once
- Do NOT speculate about speedups — measure everything
- Do NOT copy tuning parameters from other kernels without re-measuring
- Do NOT ignore PMC counter data
- Do NOT continue tuning past the gate — stop when target is met
{phases_section}
{backend_knowledge}
{f"{chr(10)}## Prior Knowledge (from auto-evolution){chr(10)}{chr(10)}{pre_task_context}{chr(10)}" if pre_task_context else ""}
"""
