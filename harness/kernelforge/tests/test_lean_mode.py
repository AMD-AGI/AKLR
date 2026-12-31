# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Token-lean prompt mode tests."""

from __future__ import annotations

from click.testing import CliRunner

from kernel_agents.cli import main
from kernel_agents.config import Config
from kernel_agents.orchestrator.prompt_budget import (
    apply_lean_prompt_budget,
    fellow_reference_policy,
    lean_agent_tools,
    lean_policy_section,
    limit_text,
    production_quality_section,
    tool_discipline_section,
    validate_first_principles_task_card,
)


def test_production_quality_contract_is_kernel_aware():
    contract = production_quality_section()

    assert "shortest coherent implementation" in contract
    assert "dataflow rewrite is valid" in contract
    assert "one-off tile sizes inline" in contract
    assert "kernel constexpr booleans are allowed" in contract


def test_lean_mode_defaults_to_true_for_claude(monkeypatch):
    monkeypatch.setenv("GPU_TARGET", "gfx942")
    monkeypatch.setenv("KERNEL_AGENTS_PROVIDER", "claude")
    monkeypatch.delenv("KERNEL_AGENTS_LEAN_MODE", raising=False)

    config = Config.from_env()

    assert config.lean_mode is True
    assert config.lean_max_program_chars == 8000
    assert config.lean_max_context_chars == 4000
    assert config.lean_max_history_chars == 4000
    assert config.lean_effort == "medium"
    assert config.lean_claude_disable_bash is True
    assert config.lean_isolate_settings is True
    assert lean_agent_tools(config) == ["Read", "Edit", "Grep", "Glob"]


def test_lean_mode_defaults_to_true_for_codex(monkeypatch):
    monkeypatch.setenv("GPU_TARGET", "gfx942")
    monkeypatch.delenv("KERNEL_AGENTS_LEAN_MODE", raising=False)
    monkeypatch.delenv("KERNEL_AGENTS_CODEX_PATCH_ONLY", raising=False)

    config = Config.from_env(provider="codex")

    assert config.lean_mode is True
    assert config.codex_forbid_deterministic_tests is True
    assert config.codex_patch_only is True


def test_codex_patch_only_can_be_disabled_explicitly(monkeypatch):
    monkeypatch.setenv("GPU_TARGET", "gfx942")
    monkeypatch.setenv("KERNEL_AGENTS_PROVIDER", "codex")
    monkeypatch.setenv("KERNEL_AGENTS_LEAN_MODE", "1")
    monkeypatch.setenv("KERNEL_AGENTS_CODEX_PATCH_ONLY", "0")

    config = Config.from_env()

    assert config.lean_mode is True
    assert config.codex_patch_only is False


def test_lean_mode_env_can_disable_default(monkeypatch):
    monkeypatch.setenv("GPU_TARGET", "gfx942")
    monkeypatch.setenv("KERNEL_AGENTS_LEAN_MODE", "0")

    config = Config.from_env()

    assert config.lean_mode is False


def test_lean_mode_reads_env_budgets(monkeypatch):
    monkeypatch.setenv("GPU_TARGET", "gfx942")
    monkeypatch.setenv("KERNEL_AGENTS_LEAN_MODE", "1")
    monkeypatch.setenv("KERNEL_AGENTS_LEAN_MAX_PROGRAM_CHARS", "101")
    monkeypatch.setenv("KERNEL_AGENTS_LEAN_MAX_CONTEXT_CHARS", "102")
    monkeypatch.setenv("KERNEL_AGENTS_LEAN_MAX_HISTORY_CHARS", "103")
    monkeypatch.setenv("KERNEL_AGENTS_LEAN_INCLUDE_FELLOW_PROMPT", "yes")
    monkeypatch.setenv("KERNEL_AGENTS_LEAN_THINKING_BUDGET", "777")
    monkeypatch.setenv("KERNEL_AGENTS_LEAN_MAX_TURNS", "9")
    monkeypatch.setenv("KERNEL_AGENTS_LEAN_EFFORT", "XHIGH")
    monkeypatch.setenv("KERNEL_AGENTS_LEAN_DISABLE_BASH", "0")
    monkeypatch.setenv("KERNEL_AGENTS_LEAN_ISOLATE_SETTINGS", "0")

    config = Config.from_env()

    assert config.lean_mode is True
    assert config.lean_max_program_chars == 101
    assert config.lean_max_context_chars == 102
    assert config.lean_max_history_chars == 103
    assert config.lean_include_fellow_prompt is True
    assert config.lean_thinking_budget == 777
    assert config.lean_max_turns == 9
    assert config.lean_effort == "xhigh"
    assert config.lean_claude_disable_bash is False
    assert config.lean_isolate_settings is False


def test_limit_text_keeps_head_and_tail():
    text = "A" * 100 + "M" * 100 + "Z" * 100

    out = limit_text(text, label="history", max_chars=140)

    assert "history compacted by KernelForge lean mode" in out
    assert "AAAA" in out
    assert "ZZZZ" in out
    assert "MMMMMMMMMMMMMMMM" not in out


def test_first_principles_task_card_guard_accepts_structural_card():
    card = """\
Scope: TP4/EP1, seq 1,2,3,4,6,12,18,24.
One lever only: reduce partial-kernel traffic.
Reject: gate-only edits and precision changes.
"""

    assert validate_first_principles_task_card(card) == []


def test_first_principles_task_card_guard_rejects_generic_prompt():
    card = "Please improve performance and make this faster."

    errors = validate_first_principles_task_card(card)

    assert any("structural lever" in error for error in errors)
    assert any("generic" in error for error in errors)


def test_apply_lean_prompt_budget_noops_when_disabled():
    config = Config(gpu_target="gfx942", lean_mode=False)

    assert apply_lean_prompt_budget(
        config,
        program_md="p" * 200,
        pre_task_context="c" * 200,
        experiment_history="h" * 200,
    ) == ("p" * 200, "c" * 200, "h" * 200)


def test_apply_lean_prompt_budget_compacts_each_section():
    config = Config(
        gpu_target="gfx942",
        lean_mode=True,
        lean_max_program_chars=80,
        lean_max_context_chars=90,
        lean_max_history_chars=100,
    )

    program, context, history = apply_lean_prompt_budget(
        config,
        program_md="p" * 500,
        pre_task_context="c" * 500,
        experiment_history="h" * 500,
    )

    assert "program compacted" in program
    assert "prior knowledge compacted" in context
    assert "recent iterations compacted" in history


def test_lean_mode_omits_full_fellow_prompt_by_default():
    config = Config(gpu_target="gfx942", lean_mode=True)

    out = fellow_reference_policy(config, "flydsl-fellow", "FULL PROMPT")

    assert "lean summary" in out
    assert "FULL PROMPT" not in out


def test_lean_policy_section_is_empty_when_disabled():
    assert lean_policy_section(Config(gpu_target="gfx942", lean_mode=False)) == ""
    assert "KernelForge lean-mode policy" in lean_policy_section(
        Config(gpu_target="gfx942", lean_mode=True)
    )


def test_full_context_restores_claude_shell_policy(monkeypatch):
    monkeypatch.setenv("GPU_TARGET", "gfx942")
    monkeypatch.setenv("KERNEL_AGENTS_LEAN_MODE", "0")
    monkeypatch.delenv("KERNEL_AGENTS_LEAN_DISABLE_BASH", raising=False)

    config = Config.from_env(provider="claude")

    assert lean_agent_tools(config) == ["Read", "Edit", "Grep", "Glob", "Bash"]
    assert "rtk" in tool_discipline_section(config)


def test_run_cli_lean_override_reaches_config(monkeypatch, tmp_path):
    from kernel_agents import orchestrator

    task = tmp_path / "task.yaml"
    task.write_text("task_id: x\nbackends: [hip]\n")
    captured = []

    async def fake_run(**kwargs):
        captured.append(kwargs["config"])

    monkeypatch.setattr(orchestrator, "run_orchestrator", fake_run)
    result = CliRunner().invoke(main, [
        "run",
        str(task),
        "--provider",
        "codex",
        "--gpu-target",
        "gfx942",
        "--lean",
    ])

    assert result.exit_code == 0
    assert captured[0].lean_mode is True


def test_loop_cli_lean_override_reaches_config(monkeypatch, tmp_path):
    import kernel_agents.loop as loop_pkg

    task = tmp_path / "task.yaml"
    kernel = tmp_path / "kernel.py"
    driver = tmp_path / "driver.py"
    task.write_text("task_id: x\nbackends: [hip]\nshapes: {}\n")
    kernel.write_text("# kernel\n")
    driver.write_text("# driver\n")
    captured = []

    class FakeLoop:
        def __init__(self, _iter_config, _tracker, config):
            captured.append(config)

        async def run(self, **_kwargs):
            pass

    monkeypatch.setattr(loop_pkg, "IterationLoop", FakeLoop)

    result = CliRunner().invoke(main, [
        "loop",
        str(task),
        "--kernel",
        str(kernel),
        "--driver",
        str(driver),
        "--provider",
        "codex",
        "--lean",
        "--no-agent",
    ])

    assert result.exit_code == 0
    assert captured[0].lean_mode is True
