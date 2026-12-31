# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""SDK MCP server wrapping the existing hand-rolled tool registry.

`server.py` defines `TOOL_DEFINITIONS` + a hand-written `handle_tool_call`
dispatcher.
The local SDK path needs a real `create_sdk_mcp_server(...)` instance that
gets passed to `ClaudeAgentOptions.mcp_servers`. Until this file existed,
the `mcp__gpu__*` tools listed in every fellow's `allowed_tools` were
unreachable — the SDK had no server registered under the `gpu` name.

This module wraps each `TOOL_DEFINITIONS` entry as an `@tool`-decorated
async function that delegates straight back to `handle_tool_call`, so
there's a single source of truth for tool behavior and no logic
duplicated between the cloud and SDK paths.
"""

from __future__ import annotations

from typing import Any

from claude_agent_sdk import create_sdk_mcp_server, tool

from kernel_agents.mcp_server.server import (
    TOOL_DEFINITIONS,
    handle_tool_call,
)


def _make_tool_wrapper(tool_name: str, description: str, input_schema: dict):
    """Build one SDK `@tool`-decorated function delegating to handle_tool_call.

    Closure captures `tool_name` so each generated wrapper dispatches to
    the correct branch of `handle_tool_call`. Keeping the dispatch
    centralized in `server.py` keeps the tool logic in one place —
    only the framing differs.
    """
    @tool(tool_name, description, input_schema)
    async def _wrapper(args: dict[str, Any]) -> dict[str, Any]:
        return await handle_tool_call(tool_name, args)
    return _wrapper


def build_gpu_mcp_server():
    """Return the SDK MCP server config for the GPU toolchain.

    Pass the returned config into `ClaudeAgentOptions.mcp_servers={"gpu": ...}`.
    The fellow's `allowed_tools=["mcp__gpu__build", ...]` then resolves to
    these handlers; without this server they don't resolve at all.
    """
    tools = [
        _make_tool_wrapper(td["name"], td["description"], td["inputSchema"])
        for td in TOOL_DEFINITIONS
    ]
    return create_sdk_mcp_server(name="gpu", version="1.0.0", tools=tools)
