# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for fellow agent definitions."""

from kernel_agents.config import Config
from kernel_agents.fellows.base import build_fellow_definitions


def test_build_all_fellows():
    config = Config(gpu_target="gfx950")
    defs = build_fellow_definitions(config)

    assert set(defs) == {"flydsl-fellow", "triton-fellow", "hip-fellow", "reviewer", "architect"}


def test_fellow_structure():
    config = Config(gpu_target="gfx950")
    defs = build_fellow_definitions(config)

    for name, defn in defs.items():
        assert defn.description, f"{name} missing description"
        assert defn.prompt, f"{name} missing prompt"
        assert defn.tools is not None, f"{name} missing tools"
        assert len(defn.description) > 20, f"{name} description too short"
        assert len(defn.prompt) > 200, f"{name} prompt too short"
        # Fellows should NOT have the Agent tool
        assert "Agent" not in defn.tools, f"{name} should not have Agent tool"


def test_fellow_prompts_include_gpu_target():
    config = Config(gpu_target="gfx942")
    defs = build_fellow_definitions(config)

    for name, defn in defs.items():
        assert "gfx942" in defn.prompt, f"{name} prompt missing GPU target"


def test_fellow_tools_include_mcp():
    config = Config(gpu_target="gfx950")
    defs = build_fellow_definitions(config)

    # Backend fellows have full MCP tools; specialists (reviewer, architect) may not
    backend_fellows = ["flydsl-fellow", "triton-fellow", "hip-fellow"]
    for name in backend_fellows:
        tools = defs[name].tools
        assert "mcp__gpu__build" in tools, f"{name} missing build tool"
        assert "mcp__gpu__test" in tools, f"{name} missing test tool"
        assert "mcp__gpu__bench" in tools, f"{name} missing bench tool"
        assert "mcp__gpu__pmc" in tools, f"{name} missing pmc tool"

    # Reviewer has read-only tools (by design)
    assert "Read" in defs["reviewer"].tools
    assert "mcp__gpu__build" not in defs["reviewer"].tools

    # Architect can profile but not build
    assert "mcp__gpu__pmc" in defs["architect"].tools
