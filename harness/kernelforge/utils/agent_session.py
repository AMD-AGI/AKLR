# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""One agent session that may read, edit and run commands in a folder: forge-finalize's review and
forge-distill's curator. Claude through the Claude Agent SDK, Codex through the engine's ``run_codex_exec``."""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

MAX_TURNS = 200
TIMEOUT_SEC = 3 * 3600


def provider_of(model: str, agent_backend: str) -> str:
    """``claude`` or ``codex``: as given, else by the model's name."""
    if agent_backend:
        return agent_backend
    return "codex" if model and not model.lower().startswith("claude") else "claude"


@dataclass(frozen=True)
class AgentRuntime:
    """Which agent runs a session, and how hard it thinks."""

    model: str = ""
    backend: str = ""
    effort: str = ""
    timeout_sec: int = TIMEOUT_SEC

    @property
    def provider(self) -> str:
        return provider_of(self.model, self.backend)


async def _claude(runtime: AgentRuntime, system: str, prompt: str, cwd: Path, add_dirs: list[str]) -> str:
    from claude_agent_sdk import ClaudeAgentOptions, query
    from kernel_agents.orchestrator.agent import _resolve_claude_cli

    options = ClaudeAgentOptions(
        model=runtime.model or None,
        cwd=str(cwd),
        add_dirs=add_dirs,
        allowed_tools=["Read", "Edit", "Write", "Grep", "Glob", "Bash"],
        permission_mode=os.environ.get("FORGE_PERMISSION_MODE", "acceptEdits"),
        system_prompt=system,
        max_turns=MAX_TURNS,
        setting_sources=[],
        cli_path=_resolve_claude_cli(),
        **({"effort": runtime.effort} if runtime.effort else {}),
    )
    text, final = [], ""
    async for message in query(prompt=prompt, options=options):
        if getattr(message, "is_error", False):
            raise RuntimeError(str(getattr(message, "result", "") or "the session failed"))
        if getattr(message, "result", None) and not hasattr(message, "content"):
            final = str(message.result)
        for block in getattr(message, "content", None) or []:
            if hasattr(block, "text"):
                text.append(block.text)
    return final or "\n".join(text)


async def _codex(runtime: AgentRuntime, system: str, prompt: str, cwd: Path, add_dirs: list[str]) -> str:
    from kernel_agents.orchestrator.codex import run_codex_exec

    result = await run_codex_exec(
        f"{system}\n\n{prompt}",
        cwd=str(cwd),
        model=runtime.model,
        reasoning_effort=runtime.effort,
        timeout_sec=runtime.timeout_sec,
        additional_dirs=add_dirs,
        # The runtime the loop's own Codex agent runs on (kernel_agents.config.Config).
        runtime=os.environ.get("KERNEL_AGENTS_CODEX_RUNTIME", "sdk").strip().lower(),
    )
    return result.final_text


def _session_errors() -> tuple[type[BaseException], ...]:
    """What a failed session raises: the Claude Agent SDK's own errors derive from ``Exception`` alone."""
    errors: tuple[type[BaseException], ...] = (asyncio.TimeoutError, RuntimeError, OSError)
    try:
        from claude_agent_sdk import ClaudeSDKError
    except ImportError:
        return errors
    return (*errors, ClaudeSDKError)


async def run_session(
    runtime: AgentRuntime, *, system: str, prompt: str, cwd: str | Path, add_dirs: list[str] = ()
) -> str | None:
    """The session's last reply, or None when it failed, so a failure never reads as a clean answer."""
    run = _codex if runtime.provider == "codex" else _claude
    try:
        return await asyncio.wait_for(
            run(runtime, system, prompt, Path(cwd), [str(folder) for folder in add_dirs]),
            timeout=runtime.timeout_sec,
        )
    except _session_errors() as error:
        log.warning("agent session failed: %s", error)
        print(f"agent session failed: {type(error).__name__}: {error}")
        return None
