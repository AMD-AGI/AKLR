# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""HIP Fellow agent definition."""

from __future__ import annotations

from kernel_agents.config import Config
from kernel_agents.fellows.base import FELLOW_TOOLS
from kernel_agents.fellows.hip.prompts import build_system_prompt


def make_definition(
    config: Config,
    knowledge_content: str,
    workspace_context: str = "",
    coord_context: str = "",
    skill_context: str = "",
) -> dict:
    """Create the HIP Fellow AgentDefinition dict."""
    return {
        "description": (
            "HIP C++ and HipKittens GPU kernel development specialist. "
            "Use for writing, optimizing, and profiling raw HIP kernels "
            "with explicit MFMA intrinsics, register pinning, AGPR management, "
            "shared memory tiling, software pipelining, and scheduling barriers. "
            "Covers both hand-written HIP (inline asm, BufferSRD, direct-to-LDS) "
            "and HipKittens tile abstractions (st/rt/gl tiles, warp-level MMA)."
        ),
        "prompt": build_system_prompt(config.gpu_target, knowledge_content,
                                       workspace_context, coord_context,
                                       skill_context),
        "tools": FELLOW_TOOLS,
        "model": config.model,
    }
