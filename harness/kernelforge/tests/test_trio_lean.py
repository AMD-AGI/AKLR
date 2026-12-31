# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Lean-mode contracts shared by the Claude trio implementation."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from types import SimpleNamespace

from kernel_agents.config import Config


def test_claude_trio_uses_bounded_context_and_host_owned_diff(monkeypatch, tmp_path):
    import claude_agent_sdk

    from kernel_agents.fellows import base
    from kernel_agents.orchestrator import trio

    captured_options = []
    captured_prompts = []

    @dataclass
    class FakeOptions:
        model: str = ""
        cwd: str = ""
        allowed_tools: list[str] = field(default_factory=list)
        max_turns: int = 0
        permission_mode: str = ""
        system_prompt: str = ""
        effort: str | None = None
        thinking: dict | None = None
        setting_sources: list | None = None
        extra_args: dict = field(default_factory=dict)

        def __post_init__(self):
            captured_options.append(self)

    class TextBlock:
        def __init__(self, text):
            self.text = text

    ToolUseBlock = type("ToolUseBlock", (), {})
    plan = """PROFILE: memory
KB_BASIS: pitfalls.md
BOTTLENECK: memory
CHANGE: reduce traffic
LOCATION: kernel.py:1
EXPECTED: 5%
RISKS: none
TEST: host benchmark"""
    responses = [
        (plan, True),
        ("VERDICT: APPROVE", False),
        ("IMPLEMENTED: reduced one redundant load", False),
        ("VERDICT: APPROVE", False),
    ]

    async def fake_query(*, prompt, options):
        captured_prompts.append(prompt)
        text, include_read = responses.pop(0)
        blocks = [TextBlock(text)]
        if include_read:
            read = ToolUseBlock()
            read.name = "Read"
            read.input = {"file_path": str(tmp_path / "knowledge_base/flydsl/pitfalls.md")}
            blocks.append(read)
        yield SimpleNamespace(content=blocks, usage={})

    monkeypatch.setattr(claude_agent_sdk, "ClaudeAgentOptions", FakeOptions)
    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)
    monkeypatch.setattr(
        base,
        "build_fellow_definitions",
        lambda _config: (_ for _ in ()).throw(
            AssertionError("lean trio must not build every full fellow prompt")
        ),
    )

    kernel = tmp_path / "kernel.py"
    kernel.write_text("x = 1\n")
    secret = "UNFILTERED_PRIOR_MIDDLE"
    prior = "A" * 1000 + secret + "Z" * 1000
    config = Config(
        provider="claude",
        lean_mode=True,
        lean_effort="medium",
        lean_max_turns=7,
        lean_max_program_chars=500,
        lean_max_context_chars=400,
    )
    agent_fn = trio.make_trio_agent_fn(
        config,
        "scope\n" + "P" * 2000,
        fellow_name="flydsl-fellow",
        pre_task_context=prior,
    )

    result = asyncio.run(
        agent_fn(str(kernel), "[PROFILER EVIDENCE] PMC compact\n" + "H" * 2000)
    )

    assert "plan=APPROVE impl=APPROVE" in result
    assert len(captured_options) == 4
    assert all(option.effort == "medium" for option in captured_options)
    assert all(option.thinking is None for option in captured_options)
    assert all(option.setting_sources == [] for option in captured_options)
    assert all(option.max_turns == 7 for option in captured_options)
    assert all(option.permission_mode == "acceptEdits" for option in captured_options)
    assert all("Bash" not in option.allowed_tools for option in captured_options)
    assert all(
        not any(tool.startswith("mcp__") for tool in option.allowed_tools)
        for option in captured_options
    )
    assert "Edit" not in captured_options[0].allowed_tools
    assert "Write" not in captured_options[0].allowed_tools
    assert "Edit" in captured_options[2].allowed_tools
    assert max(len(option.system_prompt) for option in captured_options) < 8000
    assert all("FULL_" not in option.system_prompt for option in captured_options)
    assert all(secret not in option.system_prompt for option in captured_options)
    assert "Host-captured kernel diff" in captured_prompts[-1]
    assert "Run `rtk git diff`" not in captured_prompts[-1]
