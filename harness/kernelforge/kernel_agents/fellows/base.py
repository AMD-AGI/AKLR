# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Base fellow agent factory — builds AgentDefinition objects for all backends."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from claude_agent_sdk import AgentDefinition

from kernel_agents.config import Config
from kernel_agents.knowledge import (
    build_fellow_skill_context,
    build_knowledge_index,
    build_skill_context,
)

if TYPE_CHECKING:
    from kernel_agents.workspace.coordinator import FellowCoordinator
    from kernel_agents.workspace.repo import RepoWorkspace


def _skill_context_for(backend: str, config: Config) -> str:
    """Workspace-native skills first; the vendored rocm-docs pack is a fallback.

    See knowledge/skills.py:build_fellow_skill_context — the checkout's own
    version-matched `.claude/skills` win, and the pinned pack only fills the gap
    when no workspace knowledge is present.
    """
    return build_fellow_skill_context(
        backend, config.skills_dir, config.workspace, config.skills_cache_dir
    )

log = logging.getLogger(__name__)


def _dict_to_agent_def(d: dict) -> AgentDefinition:
    """Convert a fellow definition dict to an AgentDefinition dataclass."""
    return AgentDefinition(
        description=d.get("description", ""),
        prompt=d.get("prompt", ""),
        tools=d.get("tools"),
        model=d.get("model"),
    )

# Registry of backend → fellow module (kernel-building fellows)
FELLOW_BACKENDS = ["flydsl", "triton", "hip"]

# Non-backend agents — different roles, different tool sets.
#   reviewer, architect: design/review
SPECIALIST_AGENTS = ["reviewer", "architect"]

# Tools available to all fellow agents (NO Agent tool — fellows can't spawn sub-subagents)
FELLOW_TOOLS = [
    "Read", "Edit", "Write", "Bash", "Glob", "Grep",
    "mcp__gpu__build",
    "mcp__gpu__test",
    "mcp__gpu__bench",
    "mcp__gpu__oracle",
    "mcp__gpu__sweep",
    "mcp__gpu__pmc",
    "mcp__gpu__registers",
]


def _build_combined_kb(backend: str, config: Config) -> str:
    """Build the fellow's knowledge from the local file index."""
    local_kb = build_knowledge_index(backend, config.knowledge_dir)
    log.info("KB[%s] local=%d chars", backend, len(local_kb))
    return local_kb


def build_single_fellow_prompt(config: Config, fellow_name: str) -> str:
    """Build just ONE fellow's system prompt (local KB + skills, no network).

    The forge-loop runs a single fellow per kernel as a flat agent (no
    orchestrator), so it needs that fellow's domain expertise (e.g. triton-fellow's
    tile/autotune tuning + "SNR>=30, one variable at a time" discipline) without spinning up the full multi-fellow orchestrator.
    Uses the local file KB only (no network call) so it is fast and never
    blocks the loop. Returns the prompt text, or "" for an unknown fellow.
    """
    makers = {
        "flydsl-fellow": "kernel_agents.fellows.flydsl.agent",
        "triton-fellow": "kernel_agents.fellows.triton.agent",
        "hip-fellow": "kernel_agents.fellows.hip.agent",
    }
    module_path = makers.get(fellow_name)
    if module_path is None:
        return ""
    import importlib

    backend = fellow_name.split("-")[0]
    local_kb = build_knowledge_index(backend, config.knowledge_dir)
    skill_context = build_skill_context(backend, config.skills_dir)
    make_definition = importlib.import_module(module_path).make_definition
    definition = make_definition(config, local_kb, skill_context=skill_context)
    return str(definition.get("prompt") or "")


def build_fellow_definitions(
    config: Config,
    workspace: RepoWorkspace | None = None,
    coordinator: FellowCoordinator | None = None,
) -> dict[str, dict]:
    """Build AgentDefinition-compatible dicts for all fellow agents.

    Args:
        config: Runtime configuration.
        workspace: Optional workspace with repo structure info. When provided,
                   each fellow's prompt includes its backend's source locations,
                   dependency info, and worktree paths.
        coordinator: Optional coordinator for inter-agent messages. When provided,
                     each fellow's prompt includes unread messages and artifacts.

    Returns a dict mapping agent name to its definition dict.
    These get passed to the orchestrator's ClaudeAgentOptions.agents.
    """
    from kernel_agents.fellows.flydsl.agent import make_definition as flydsl_def
    from kernel_agents.fellows.hip.agent import make_definition as hip_def
    from kernel_agents.fellows.triton.agent import make_definition as triton_def

    makers = {
        "flydsl-fellow": flydsl_def,
        "triton-fellow": triton_def,
        "hip-fellow": hip_def,
    }

    definitions = {}
    for name, maker in makers.items():
        backend = name.split("-")[0]
        kb_content = _build_combined_kb(backend, config)
        skill_context = _skill_context_for(backend, config)

        # Add workspace context if available
        workspace_context = ""
        if workspace:
            workspace_context = workspace.context_for_fellow(backend)

        # Add coordination context if available
        coord_context = ""
        if coordinator:
            coord_context = coordinator.context_for_fellow(name)

        definitions[name] = maker(
            config, kb_content,
            workspace_context=workspace_context,
            coord_context=coord_context,
            skill_context=skill_context,
        )

    # Add specialist agents (reviewer, architect)
    from kernel_agents.fellows.architect.agent import make_definition as architect_def
    from kernel_agents.fellows.reviewer.agent import make_definition as reviewer_def

    shared_kb = _build_combined_kb("shared", config)
    ws_ctx = workspace.context_for_fellow("hip") if workspace else ""
    co_ctx = coordinator.context_for_fellow("reviewer") if coordinator else ""

    definitions["reviewer"] = reviewer_def(config, shared_kb, ws_ctx, co_ctx)
    definitions["architect"] = architect_def(config, shared_kb, ws_ctx,
                                              coordinator.context_for_fellow("architect") if coordinator else "")

    return {name: _dict_to_agent_def(d) for name, d in definitions.items()}
