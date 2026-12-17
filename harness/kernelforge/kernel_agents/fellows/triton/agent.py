# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Triton Fellow agent definition."""

from __future__ import annotations

from kernel_agents.config import Config
from kernel_agents.fellows.base import FELLOW_TOOLS
from kernel_agents.fellows.triton.prompts import build_system_prompt


def make_definition(
    config: Config,
    knowledge_content: str,
    workspace_context: str = "",
    coord_context: str = "",
    skill_context: str = "",
) -> dict:
    """Create the Triton Fellow AgentDefinition dict."""
    return {
        "description": (
            "Triton (OpenAI) kernel development specialist for AMD GPUs. "
            "Use for writing @triton.jit kernels, configuring @triton.autotune, "
            "handling AMD-specific quirks (warp size 64, MFMA mapping, buffer loads), "
            "and optimizing block sizes, num_warps, and num_stages. Good default "
            "choice when rapid prototyping is needed before committing to HIP/FlyDSL."
        ),
        "prompt": build_system_prompt(config.gpu_target, knowledge_content,
                                       workspace_context, coord_context,
                                       skill_context),
        "tools": FELLOW_TOOLS,
        "model": config.model,
    }
