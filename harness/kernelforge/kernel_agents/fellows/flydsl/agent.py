# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL Fellow agent definition."""

from __future__ import annotations

from kernel_agents.config import Config
from kernel_agents.fellows.base import FELLOW_TOOLS
from kernel_agents.fellows.flydsl.prompts import build_system_prompt


def make_definition(
    config: Config,
    knowledge_content: str,
    workspace_context: str = "",
    coord_context: str = "",
    skill_context: str = "",
) -> dict:
    """Create the FlyDSL Fellow AgentDefinition dict."""
    return {
        "description": (
            "FlyDSL (MLIR-based DSL) kernel development specialist. "
            "Use for writing kernels in FlyDSL's Python DSL, optimizing "
            "MFMA instruction usage, tuning WAVES_PER_EU and DMA knobs, "
            "and handling MFMA output layout derivation. Expert in hybrid "
            "strategies (FlyDSL + Triton/HIP for different stages)."
        ),
        "prompt": build_system_prompt(config.gpu_target, knowledge_content,
                                       workspace_context, coord_context,
                                       skill_context),
        "tools": FELLOW_TOOLS,
        "model": config.model,
    }
