# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Architect agent definition."""

from __future__ import annotations

from kernel_agents.config import Config
from kernel_agents.fellows.architect.prompts import build_system_prompt


def make_definition(
    config: Config,
    knowledge_content: str,
    workspace_context: str = "",
    coord_context: str = "",
    skill_context: str = "",
) -> dict:
    """Create the Architect AgentDefinition dict."""
    return {
        "description": (
            "Kernel Architect for design reviews and cross-fellow coordination. "
            "Analyzes problems BEFORE iteration begins: classifies bottleneck "
            "(compute/memory/LDS/register/scheduling), proposes prioritized "
            "optimization strategy, assigns work to appropriate fellows, and "
            "mediates when multiple fellows plateau or conflict."
        ),
        "prompt": build_system_prompt(config.gpu_target, knowledge_content,
                                       workspace_context, coord_context,
                                       skill_context),
        "tools": ["Read", "Grep", "Glob", "Bash",
                  "mcp__gpu__pmc", "mcp__gpu__registers"],
        "model": config.model,
    }
