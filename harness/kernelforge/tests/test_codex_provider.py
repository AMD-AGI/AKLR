# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Configuration and dispatch tests for the Codex provider."""

from __future__ import annotations

import asyncio
import atexit
import sys
from dataclasses import dataclass, field
from types import ModuleType, SimpleNamespace

import pytest
from click.testing import CliRunner

from kernel_agents import cli
from kernel_agents.cli import _agent_config, main
from kernel_agents.config import Config


@pytest.fixture(scope="module", autouse=True)
def _restore_legacy_current_loop():
    """Some legacy tests still call get_event_loop() after asyncio.run()."""
    yield
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    atexit.register(loop.close)


def test_default_provider_remains_claude(monkeypatch):
    monkeypatch.setenv("GPU_TARGET", "gfx942")
    monkeypatch.delenv("KERNEL_AGENTS_PROVIDER", raising=False)
    config = Config.from_env()
    assert config.provider == "claude"
    assert config.effective_model == "claude-opus-4-8"


def test_codex_config_uses_dedicated_model_and_cli_env(monkeypatch):
    monkeypatch.setenv("GPU_TARGET", "gfx942")
    monkeypatch.setenv("KERNEL_AGENTS_PROVIDER", "CODEX")
    monkeypatch.setenv("KERNEL_AGENTS_MODEL", "claude-custom")
    monkeypatch.setenv("KERNEL_AGENTS_CODEX_MODEL", "gpt-codex-custom")
    monkeypatch.setenv("KERNEL_AGENTS_CODEX_CLI", "/opt/codex")
    monkeypatch.setenv("KERNEL_AGENTS_CODEX_TIMEOUT_SEC", "77")

    config = Config.from_env()

    assert config.provider == "codex"
    assert config.model == "claude-custom"
    assert config.codex_model == "gpt-codex-custom"
    assert config.effective_model == "gpt-codex-custom"
    assert config.codex_cli == "/opt/codex"
    assert config.codex_timeout_sec == 77


def test_codex_sdk_and_compaction_are_default_and_configurable(monkeypatch):
    monkeypatch.setenv("KERNEL_AGENTS_CODEX_RUNTIME", "cli")
    monkeypatch.setenv("KERNEL_AGENTS_CODEX_COMPACT_TOKEN_LIMIT", "48000")

    config = Config.from_env(provider="codex")

    assert config.codex_runtime == "cli"
    assert config.codex_compact_token_limit == 48_000
    assert Config(provider="codex").codex_runtime == "sdk"


def test_codex_blank_model_delegates_to_cli_default():
    assert Config(provider="codex").effective_model == "Codex CLI default"


def test_claude_ignores_invalid_codex_only_environment(monkeypatch):
    monkeypatch.setenv("GPU_TARGET", "gfx942")
    monkeypatch.setenv("KERNEL_AGENTS_PROVIDER", "claude")
    monkeypatch.setenv("KERNEL_AGENTS_CODEX_TIMEOUT_SEC", "not-an-integer")
    monkeypatch.setenv("KERNEL_AGENTS_CODEX_MODEL", "codex-only")

    config = Config.from_env()

    assert config.provider == "claude"
    assert config.codex_timeout_sec == 1800
    assert config.codex_model == ""


def test_invalid_provider_fails_early():
    with pytest.raises(ValueError, match="unsupported agent provider"):
        Config(provider="other")


def test_new_provider_fields_preserve_legacy_positional_config_order():
    legacy_fields = [
        "rocm_path",
        "gpu_target",
        "workspace",
        "model",
        "max_turns",
        "project_root",
        "experiments_dir",
        "knowledge_dir",
        "skills_dir",
        "skills_cache_dir",
    ]
    assert list(Config.__dataclass_fields__)[:len(legacy_fields)] == legacy_fields
    config = Config("/rocm", "gfx950", "/workspace", "claude-legacy", 17)
    assert config.rocm_path == "/rocm"
    assert config.gpu_target == "gfx950"
    assert config.workspace == "/workspace"
    assert config.model == "claude-legacy"
    assert config.max_turns == 17
    assert config.provider == "claude"


def test_cli_model_override_is_routed_to_selected_provider(monkeypatch):
    monkeypatch.setenv("GPU_TARGET", "gfx942")

    codex_config = _agent_config(provider="codex", model="codex-model")
    assert codex_config.provider == "codex"
    assert codex_config.codex_model == "codex-model"
    assert codex_config.model == "claude-opus-4-8"

    claude_config = _agent_config(provider="claude", model="claude-model")
    assert claude_config.provider == "claude"
    assert claude_config.model == "claude-model"
    assert claude_config.codex_model == ""


@pytest.mark.parametrize(
    "command_name",
    ["run", "loop", "forge-loop"],
)
def test_llm_commands_expose_provider_option(command_name):
    command = main.commands[command_name]
    provider = next(param for param in command.params if param.name == "provider")
    assert set(provider.type.choices) == {"claude", "codex"}


def test_run_warns_that_codex_uses_timeout_not_max_turns(monkeypatch, tmp_path):
    task = tmp_path / "task.yaml"
    task.write_text("task_id: x\nbackends: [hip]\n")

    def close_without_running(coroutine):
        coroutine.close()

    monkeypatch.setattr(cli.asyncio, "run", close_without_running)
    result = CliRunner().invoke(main, [
        "run",
        str(task),
        "--provider",
        "codex",
        "--gpu-target",
        "gfx942",
        "--max-turns",
        "7",
    ])

    assert result.exit_code == 0
    assert "Codex CLI has no max-turns option" in result.output
    assert "KERNEL_AGENTS_CODEX_TIMEOUT_SEC=1800" in result.output


def test_run_routes_provider_specific_models_to_orchestrator(monkeypatch, tmp_path):
    from kernel_agents import orchestrator

    task = tmp_path / "task.yaml"
    task.write_text("task_id: x\nbackends: [hip]\n")
    captured = []

    async def fake_run(**kwargs):
        captured.append(kwargs["config"])

    monkeypatch.setattr(orchestrator, "run_orchestrator", fake_run)
    codex_result = CliRunner().invoke(main, [
        "run",
        str(task),
        "--provider",
        "codex",
        "--model",
        "codex-model",
        "--gpu-target",
        "gfx942",
    ])
    claude_result = CliRunner().invoke(main, [
        "run",
        str(task),
        "--provider",
        "claude",
        "--model",
        "claude-model",
        "--gpu-target",
        "gfx942",
    ])

    assert codex_result.exit_code == 0
    assert claude_result.exit_code == 0
    assert captured[0].provider == "codex"
    assert captured[0].codex_model == "codex-model"
    assert captured[0].model == "claude-opus-4-8"
    assert captured[1].provider == "claude"
    assert captured[1].model == "claude-model"
    assert captured[1].codex_model == ""


def test_make_agent_fn_dispatches_to_codex_factory(monkeypatch):
    from kernel_agents.orchestrator import agent, codex

    sentinel = object()
    captured = {}

    def fake_make(**kwargs):
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(codex, "make_codex_agent_fn", fake_make)
    config = Config(provider="codex", codex_model="gpt-test")

    result = agent.make_agent_fn(config, "program", fellow_name="triton-fellow")

    assert result is sentinel
    assert captured["config"] is config
    assert captured["program_md"] == "program"
    assert captured["fellow_name"] == "triton-fellow"


@pytest.mark.parametrize("select_from_env", [False, True])
def test_run_orchestrator_dispatches_to_codex_before_claude_startup(
    monkeypatch, select_from_env, tmp_path,
):
    from kernel_agents.orchestrator import agent, codex, launch_env

    captured = {}

    async def fake_run(**kwargs):
        captured.update(kwargs)
        return "measured GPU result"

    def fail_claude_startup(env):
        raise AssertionError("Claude startup must not run for the Codex provider")

    monkeypatch.setattr(codex, "run_codex_orchestrator", fake_run)
    monkeypatch.setattr(launch_env, "ensure_bg_ceiling", fail_claude_startup)
    monkeypatch.setenv("KERNEL_AGENTS_DECISION_CONTENT", "1")
    config = Config(
        provider="codex", codex_model="gpt-test", experiments_dir=tmp_path / "experiments"
    )
    if select_from_env:
        monkeypatch.setenv("GPU_TARGET", config.gpu_target)
        monkeypatch.setenv("KERNEL_AGENTS_PROVIDER", "codex")
        monkeypatch.setenv("KERNEL_AGENTS_EXPERIMENTS_DIR", str(config.experiments_dir))
        selected_config = None
    else:
        selected_config = config

    asyncio.run(agent.run_orchestrator(
        task_yaml="task_id: dispatch\nbackends: [hip]\n",
        config=selected_config,
        experiment_id="exp-1",
    ))

    assert captured["task_yaml"].startswith("task_id: dispatch")
    assert captured["task_path"] is None
    assert captured["config"].provider == "codex"
    assert captured["experiment_id"] == "exp-1"
    from kernel_agents.monitor.decision_timeline import DecisionTimeline

    events, _ = DecisionTimeline(config.experiments_dir).read()
    assert [event["decision"] for event in events] == ["INVOKE", "RETURN"]
    assert DecisionTimeline(config.experiments_dir).load_content(events[-1])["response"] == (
        "measured GPU result"
    )


def test_make_trio_agent_fn_forwards_complete_codex_contract(monkeypatch):
    from kernel_agents.orchestrator import codex, trio
    from kernel_agents.tracker import UsageAccumulator

    sentinel = object()
    captured = {}

    def fake_make(**kwargs):
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(codex, "make_codex_trio_agent_fn", fake_make)
    config = Config(provider="codex", codex_model="gpt-test")
    usage = UsageAccumulator()
    primary_shape = {"m": 128, "n": 256}

    result = trio.make_trio_agent_fn(
        config=config,
        program_md="program",
        fellow_name="triton-fellow",
        pre_task_context="prior",
        driver_script="/repo/driver.py",
        primary_shape=primary_shape,
        max_revision_rounds=2,
        usage=usage,
    )

    assert result is sentinel
    assert captured == {
        "config": config,
        "program_md": "program",
        "fellow_name": "triton-fellow",
        "pre_task_context": "prior",
        "driver_script": "/repo/driver.py",
        "primary_shape": primary_shape,
        "max_revision_rounds": 2,
        "usage": usage,
    }


def test_loop_trio_cli_executes_codex_route(monkeypatch, tmp_path):
    import kernel_agents.loop as loop_package
    from kernel_agents import tracker
    from kernel_agents.loop import program
    from kernel_agents.orchestrator import trio

    monkeypatch.setenv("KERNEL_AGENTS_PRECEDENT_SEARCH", "0")

    task = tmp_path / "task.yaml"
    task.write_text(
        "task_id: route\n"
        "operation: gemm\n"
        "backends: [hip]\n"
        "noise_floor_pct: 0.5\n"
        "shapes:\n"
        "  primary: {m: 128, n: 256}\n"
        "targets: {wall_ms: 1.0}\n"
    )
    workspace = tmp_path / "repo"
    workspace.mkdir()
    kernel = workspace / "kernel.py"
    kernel.write_text("x = 1\n")
    driver = workspace / "driver.py"
    driver.write_text("print('driver')\n")
    captured = {}
    sentinel = object()

    class FakeLoop:
        def __init__(self, iter_config, experiment_tracker, config):
            captured["iter_config"] = iter_config
            captured["loop_config"] = config

        async def run(self, **kwargs):
            captured["run_kwargs"] = kwargs

    def fake_trio(**kwargs):
        captured["trio_kwargs"] = kwargs
        return sentinel

    monkeypatch.setattr(loop_package, "IterationLoop", FakeLoop)
    monkeypatch.setattr(tracker, "ExperimentTracker", lambda path: object())
    monkeypatch.setattr(program, "generate_program_md", lambda *args, **kwargs: "program")
    monkeypatch.setattr(trio, "make_trio_agent_fn", fake_trio)

    result = CliRunner().invoke(main, [
        "loop",
        str(task),
        "--kernel",
        str(kernel),
        "--driver",
        str(driver),
        "--workspace",
        str(workspace),
        "--git-branch",
        "diagnostic-branch",
        "--max-iters",
        "1",
        "--max-hours",
        "0.01",
        "--provider",
        "codex",
        "--model",
        "gpt-route",
        "--lean",
        "--trio",
    ])

    assert result.exit_code == 0, result.output
    assert captured["loop_config"].provider == "codex"
    assert captured["loop_config"].lean_mode is True
    assert captured["loop_config"].codex_model == "gpt-route"
    assert captured["loop_config"].workspace == str(workspace.resolve())
    assert captured["iter_config"].noise_floor_pct == 0.5
    assert captured["iter_config"].git_branch == "diagnostic-branch"
    assert captured["trio_kwargs"]["config"] is captured["loop_config"]
    assert captured["trio_kwargs"]["driver_script"] == str(driver.resolve())
    assert captured["trio_kwargs"]["primary_shape"] == {"m": 128, "n": 256}
    assert captured["run_kwargs"]["agent_fn"] is sentinel
    assert captured["run_kwargs"]["usage"] is captured["trio_kwargs"]["usage"]
    assert "codex: gpt-route" in result.output


def test_forge_loop_cli_executes_codex_route_with_usage(monkeypatch, tmp_path):
    import kernel_agents.loop as loop_package
    from kernel_agents import tracker
    from kernel_agents.orchestrator import agent

    workspace = tmp_path / "repo"
    workspace.mkdir()
    kernel = workspace / "kernel.py"
    kernel.write_text("x = 1\n")
    driver = workspace / "driver.py"
    driver.write_text("print('driver')\n")
    task_card = workspace / "task_card.md"
    task_card.write_text(
        "Scope: seq 1,2,3,4,6,12,18,24.\n"
        "One lever only: reduce partial-kernel traffic.\n"
        "Reject: gate-only edits and precision changes.\n"
    )
    experiments = tmp_path / "experiments"
    captured = {}
    sentinel = object()

    class FakeLoop:
        def __init__(self, iter_config, experiment_tracker, config):
            self.ic = iter_config
            self.best_wall_ms = None
            self.experiment = None
            captured["iter_config"] = iter_config
            captured["loop_config"] = config

        async def run(self, **kwargs):
            captured["run_kwargs"] = kwargs
            self.ic.baseline_wall_ms = 1.0
            self.best_wall_ms = 0.8
            self.experiment = SimpleNamespace(experiment_id="exp-codex")

    def fake_agent(**kwargs):
        captured["agent_kwargs"] = kwargs
        return sentinel

    monkeypatch.setattr(loop_package, "IterationLoop", FakeLoop)
    monkeypatch.setattr(tracker, "ExperimentTracker", lambda path: object())
    monkeypatch.setattr(agent, "make_agent_fn", fake_agent)

    result = CliRunner().invoke(main, [
        "forge-loop",
        "--kernel",
        str(kernel),
        "--driver",
        str(driver),
        "--workspace",
        str(workspace),
        "--experiments-dir",
        str(experiments),
        "--max-iters",
        "1",
        "--max-hours",
        "0.05",
        "--provider",
        "codex",
        "--model",
        "gpt-route",
        "--noise-floor-pct",
        "0.75",
        "--cheap-gate-max-correctness-stage",
        "1",
        "--small-change-escalate-after",
        "2",
        "--small-change-max-diff-lines",
        "12",
        "--require-structural-rewrite",
        "--task-card-file",
        str(task_card),
    ])

    assert result.exit_code == 0, result.output
    assert captured["loop_config"].provider == "codex"
    assert captured["loop_config"].codex_model == "gpt-route"
    assert captured["loop_config"].workspace == str(workspace.resolve())
    assert captured["iter_config"].noise_floor_pct == 0.75
    assert captured["iter_config"].cheap_gate_max_correctness_stage == 1
    assert captured["iter_config"].small_change_escalate_after == 2
    assert captured["iter_config"].small_change_max_diff_lines == 12
    assert captured["iter_config"].require_structural_rewrite is True
    assert captured["agent_kwargs"]["config"] is captured["loop_config"]
    assert captured["run_kwargs"]["agent_fn"] is sentinel
    assert captured["run_kwargs"]["usage"] is captured["agent_kwargs"]["usage"]
    assert "One lever only" in captured["agent_kwargs"]["program_md"]
    assert '"improved": true' in result.output
    assert '"experiment_id": "exp-codex"' in result.output


def test_forge_loop_requires_first_principles_task_card(tmp_path):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    kernel = workspace / "kernel.py"
    kernel.write_text("x = 1\n")
    driver = workspace / "driver.py"
    driver.write_text("print('driver')\n")

    result = CliRunner().invoke(main, [
        "forge-loop",
        "--kernel",
        str(kernel),
        "--driver",
        str(driver),
        "--workspace",
        str(workspace),
        "--experiments-dir",
        str(tmp_path / "experiments"),
        "--max-iters",
        "1",
        "--provider",
        "codex",
    ])

    assert result.exit_code != 0
    assert "first-principles task card required" in result.output


def test_forge_loop_wires_usage_for_claude(monkeypatch, tmp_path):
    import kernel_agents.loop as loop_package
    from kernel_agents import tracker
    from kernel_agents.orchestrator import agent

    workspace = tmp_path / "repo"
    workspace.mkdir()
    kernel = workspace / "kernel.py"
    driver = workspace / "driver.py"
    kernel.write_text("x = 1\n")
    driver.write_text("print('driver')\n")
    captured = {}
    sentinel = object()

    class FakeLoop:
        def __init__(self, iter_config, experiment_tracker, config):
            self.ic = iter_config
            self.best_wall_ms = None
            self.experiment = None

        async def run(self, **kwargs):
            captured["run_kwargs"] = kwargs
            self.ic.baseline_wall_ms = 1.0
            self.best_wall_ms = 0.9
            self.experiment = SimpleNamespace(experiment_id="exp-claude")

    def fake_agent(**kwargs):
        captured["agent_kwargs"] = kwargs
        return sentinel

    monkeypatch.setattr(loop_package, "IterationLoop", FakeLoop)
    monkeypatch.setattr(tracker, "ExperimentTracker", lambda path: object())
    monkeypatch.setattr(agent, "make_agent_fn", fake_agent)

    result = CliRunner().invoke(main, [
        "forge-loop",
        "--kernel", str(kernel),
        "--driver", str(driver),
        "--workspace", str(workspace),
        "--experiments-dir", str(tmp_path / "experiments"),
        "--max-iters", "1",
        "--provider", "claude",
        "--allow-missing-task-card",
    ])

    assert result.exit_code == 0, result.output
    usage = captured["agent_kwargs"]["usage"]
    assert usage is not None
    assert captured["run_kwargs"]["agent_fn"] is sentinel
    assert captured["run_kwargs"]["usage"] is usage


def test_default_agent_factory_preserves_claude_contract(monkeypatch, tmp_path):
    import claude_agent_sdk

    from kernel_agents.fellows import base
    from kernel_agents.orchestrator import agent, launch_env
    from kernel_agents.tracker import UsageAccumulator

    captured = {}

    class FakeOptions:
        def __init__(self, **kwargs):
            captured["options"] = kwargs

    async def fake_query(*, prompt, options):
        captured["prompt"] = prompt
        captured["options_object"] = options
        yield SimpleNamespace(
            content=[SimpleNamespace(text="legacy rationale")],
            is_error=False,
            usage={"input_tokens": 10, "output_tokens": 2},
            total_cost_usd=0.01,
        )

    monkeypatch.setattr(claude_agent_sdk, "ClaudeAgentOptions", FakeOptions)
    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)
    monkeypatch.setattr(base, "build_single_fellow_prompt", lambda *args: "")
    monkeypatch.setattr(agent, "_resolve_claude_cli", lambda: "/fake/claude")
    monkeypatch.setattr(launch_env, "ensure_bg_ceiling", lambda env: None)
    kernel = tmp_path / "kernel.py"
    kernel.write_text("x = 1\n")
    usage = UsageAccumulator()
    config = Config(model="claude-legacy", max_turns=17, lean_mode=False)

    agent_fn = agent.make_agent_fn(config, "program", usage=usage)
    rationale = asyncio.run(agent_fn(str(kernel), "history"))

    assert rationale == "legacy rationale"
    assert captured["options"]["model"] == "claude-legacy"
    assert captured["options"]["cwd"] == str(tmp_path)
    assert captured["options"]["allowed_tools"] == [
        "Read", "Edit", "Grep", "Glob", "Bash",
    ]
    assert captured["options"]["max_turns"] == 17
    assert captured["options"]["permission_mode"] == "acceptEdits"
    assert captured["options"]["cli_path"] == "/fake/claude"
    assert usage.totals()["calls"] == 1
    assert "cost_available" not in usage.totals()


def test_lean_claude_uses_bounded_tools_effort_and_isolated_settings(
    monkeypatch,
    tmp_path,
):
    import claude_agent_sdk

    from kernel_agents.fellows import base
    from kernel_agents.orchestrator import agent, launch_env

    captured = {}

    @dataclass
    class FakeOptions:
        model: str = ""
        cwd: str = ""
        allowed_tools: list = field(default_factory=list)
        max_turns: int = 0
        permission_mode: str = ""
        system_prompt: str = ""
        effort: str | None = None
        thinking: dict | None = None
        setting_sources: list | None = None
        extra_args: dict = field(default_factory=dict)
        cli_path: str = ""

        def __post_init__(self):
            captured["options"] = self

    async def fake_query(*, prompt, options):
        yield SimpleNamespace(
            content=[SimpleNamespace(text="ok")],
            is_error=False,
            usage={},
            total_cost_usd=0.0,
        )

    monkeypatch.setattr(claude_agent_sdk, "ClaudeAgentOptions", FakeOptions)
    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)
    monkeypatch.setattr(base, "build_single_fellow_prompt", lambda *args: "")
    monkeypatch.setattr(agent, "_resolve_claude_cli", lambda: "/fake/claude")
    monkeypatch.setattr(launch_env, "ensure_bg_ceiling", lambda env: None)
    kernel = tmp_path / "kernel.py"
    kernel.write_text("x = 1\n")

    config = Config(lean_mode=True, lean_effort="low")
    asyncio.run(agent.make_agent_fn(config, "program")(str(kernel), "history"))

    options = captured["options"]
    assert options.allowed_tools == ["Read", "Edit", "Grep", "Glob"]
    assert options.effort == "low"
    assert options.thinking is None
    assert options.setting_sources == []
    assert "## Production code quality" in options.system_prompt
