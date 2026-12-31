# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""PR Review agent definition."""

from __future__ import annotations

from kernel_agents.config import Config
from kernel_agents.fellows.reviewer.prompts import build_system_prompt


def make_definition(
    config: Config,
    knowledge_content: str,
    workspace_context: str = "",
    coord_context: str = "",
    skill_context: str = "",
) -> dict:
    """Create the PR Reviewer AgentDefinition dict."""
    return {
        "description": (
            "Kernel PR Review specialist. Reviews code changes for correctness, "
            "performance pitfalls (BLOCK_M=64 corruption, wpe mismatch, register "
            "pressure), and numerical safety. Use BEFORE benchmarking to catch "
            "issues that would waste iteration cycles."
        ),
        "prompt": build_system_prompt(config.gpu_target, knowledge_content,
                                       workspace_context, coord_context,
                                       skill_context),
        "tools": ["Read", "Grep", "Glob", "Bash"],  # Read-only + diff
        "model": config.model,
    }
