# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""GPU Toolchain MCP Server — build, test, bench, profile tools for kernel development."""

from kernel_agents.mcp_server.server import get_tool_definitions, handle_tool_call

__all__ = ["get_tool_definitions", "handle_tool_call"]
