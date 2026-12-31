# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Orchestrator agent — the top-level coordinator."""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path

import yaml

from kernel_agents.config import Config
from kernel_agents.fellows.base import build_fellow_definitions
from kernel_agents.orchestrator.prompt_budget import (
    apply_lean_prompt_budget,
    fellow_reference_policy,
    lean_agent_tools,
    lean_policy_section,
    production_quality_section,
    tool_discipline_section,
)
from kernel_agents.orchestrator.prompts import build_system_prompt
from kernel_agents.tracker import ExperimentTracker
from kernel_agents.tracker.usage import UsageAccumulator


def _resolve_claude_cli() -> str:
    """Locate the claude CLI robustly for headless / subprocess environments.

    The agent runs inside a driver subprocess that may inherit a stripped PATH,
    so ``shutil.which("claude")`` can return None and the old hardcoded
    ``/usr/local/bin/claude`` fallback may not exist -> every iteration fails
    with CLINotFoundError. Resolution order:

      1. $FORGE_CLAUDE_BIN / $CLAUDE_CLI_PATH (explicit operator override)
      2. shutil.which("claude") on the current PATH
      3. common install prefixes (system, user-local, npm global)

    Returns the first existing path, else "claude" so the SDK surfaces a clear
    error instead of a stale hardcoded path.
    """
    for env_var in ("FORGE_CLAUDE_BIN", "CLAUDE_CLI_PATH"):
        cand = os.environ.get(env_var, "").strip()
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    found = shutil.which("claude")
    if found:
        return found
    candidates = [
        "/usr/local/bin/claude",
        "/usr/bin/claude",
        str(Path.home() / ".local/bin/claude"),
        str(Path.home() / ".npm-global/bin/claude"),
        "/usr/local/lib/node_modules/.bin/claude",
        "/opt/node/bin/claude",
    ]
    for cand in candidates:
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    # Last resort: bare name; the SDK will raise a clear CLINotFoundError.
    return "claude"


def make_agent_fn(
    config: Config,
    program_md: str,
    fellow_name: str = "triton-fellow",
    pre_task_context: str = "",
    usage: UsageAccumulator | None = None,
) -> Callable[[str, str], Awaitable[str]]:
    """Create an agent_fn callback for the autonomous iteration loop.

    Returns an async function with signature:
        async fn(kernel_path: str, experiment_history_json: str) -> str

    Each call spawns a single-shot query through the configured provider that:
      1. Reads the kernel file
      2. Reviews experiment history (last 5 iterations)
      3. Proposes ONE modification to the kernel
      4. Returns the rationale for the change

    When a :class:`~kernel_agents.tracker.usage.UsageAccumulator` is supplied
    via ``usage``, each query's terminal ``ResultMessage`` token spend is folded
    into it so the loop can persist the run's total LLM cost.
    """
    if config.provider == "codex":
        if getattr(config, "codex_patch_only", False):
            from kernel_agents.orchestrator.patch_only import make_codex_patch_only_agent_fn

            return make_codex_patch_only_agent_fn(
                config=config,
                program_md=program_md,
                fellow_name=fellow_name,
                pre_task_context=pre_task_context,
                usage=usage,
            )
        from kernel_agents.orchestrator.codex import make_codex_agent_fn

        return make_codex_agent_fn(
            config=config,
            program_md=program_md,
            fellow_name=fellow_name,
            pre_task_context=pre_task_context,
            usage=usage,
        )

    # Lift the 600s background-task ceiling so long fellow build/bench sweeps aren't clipped.
    # Done at the single SDK-launch funnel so both run and loop paths inherit it; idempotent
    # and respects an explicit operator override.
    from kernel_agents.orchestrator.launch_env import ensure_bg_ceiling
    ensure_bg_ceiling(os.environ)

    try:
        from claude_agent_sdk import ClaudeAgentOptions, query
    except ImportError:
        print(
            "Error: claude-agent-sdk is not installed.\n"
            "Install it with: pip install claude-agent-sdk",
            file=sys.stderr,
        )
        raise SystemExit(1)

    program_md, pre_task_context, _ = apply_lean_prompt_budget(
        config,
        program_md=program_md,
        pre_task_context=pre_task_context,
    )

    # Fellow-specific expertise: the forge-loop runs one fellow per kernel as a
    # flat agent (no orchestrator), so without this it gets only the generic
    # instructions below and misses backend discipline (e.g. triton-fellow's
    # tile/autotune tuning). Load the fellow's prompt as
    # extra domain context; failures degrade gracefully to the generic prompt.
    fellow_context = ""
    try:
        from kernel_agents.fellows.base import build_single_fellow_prompt
        fellow_context = build_single_fellow_prompt(config, fellow_name)
    except Exception as e:  # noqa: BLE001
        print(f"  Warning: fellow prompt load failed for {fellow_name} ({e}); "
              "using generic prompt", file=sys.stderr)
    fellow_section = fellow_reference_policy(config, fellow_name, fellow_context)

    # Stable across every iteration of a loop — placed in system_prompt so the
    # underlying CLI's prompt cache reuses it instead of re-billing each call.
    base_system_prompt = f"""\
You are a GPU kernel optimization agent in an autonomous iteration loop.

## Your Task
Each invocation: read the target kernel, review the recent iteration history,
and make exactly ONE modification to improve performance. Then explain your
rationale in one sentence.

## Program (what to optimize and how)
{program_md}
{f"{chr(10)}## Prior Knowledge{chr(10)}{pre_task_context}" if pre_task_context else ""}
{fellow_section}
{lean_policy_section(config)}
{production_quality_section()}

## Instructions
1. Use Read to fetch the current kernel file (path supplied per invocation).
2. Identify the single highest-impact change based on PMC data and past results.
3. Use Edit to make exactly ONE logical change to the kernel.
4. Respond with a one-line rationale: what you changed and why.
{tool_discipline_section(config)}"""

    async def agent_fn(kernel_path: str, experiment_history: str) -> str:
        _, _, history_for_prompt = apply_lean_prompt_budget(
            config,
            program_md="",
            pre_task_context="",
            experiment_history=experiment_history,
        )
        prompt = f"""\
## Target kernel
{kernel_path}

## Recent iterations
{history_for_prompt if history_for_prompt else "(none — this is iteration 1)"}

Make one change now.
"""

        # Per-iteration turn cap. fused_moe_triton_kernels.py is 900+ lines;
        # 10 turns is too few for the agent to read + analyze + edit. Default 30,
        # overridable via FORGE_AGENT_MAX_TURNS for larger/smaller kernels.
        default_turn_cap = str(config.lean_max_turns if config.lean_mode else 100)
        turn_cap = int(os.environ.get("FORGE_AGENT_MAX_TURNS", default_turn_cap))
        # Discover the claude CLI robustly (env override + PATH + common
        # prefixes) so the SDK transport doesn't fail to find it when the driver
        # subprocess inherits a stripped PATH (RCA root cause 1).
        cli_path = _resolve_claude_cli()

        agent_tools = lean_agent_tools(config)
        option_fields = getattr(ClaudeAgentOptions, "__dataclass_fields__", None)
        supports_effort = option_fields is None or "effort" in option_fields
        if config.lean_mode and supports_effort:
            thinking_options = {"effort": config.lean_effort}
        else:
            thinking_options = {
                "thinking": {
                    "type": "enabled",
                    "budget_tokens": (
                        config.lean_thinking_budget if config.lean_mode else 3000
                    ),
                }
            }
        if (
            config.lean_mode
            and config.lean_isolate_settings
            and (option_fields is None or "setting_sources" in option_fields)
        ):
            thinking_options["setting_sources"] = []

        # acceptEdits works under root; bypassPermissions is blocked by
        # Claude Code's security policy for root/sudo.
        perm_mode = os.environ.get("FORGE_PERMISSION_MODE", "acceptEdits")

        options = ClaudeAgentOptions(
            model=config.model,
            cwd=str(Path(kernel_path).parent),
            allowed_tools=agent_tools,
            max_turns=min(config.max_turns, turn_cap),
            permission_mode=perm_mode,
            system_prompt=base_system_prompt,
            **thinking_options,
            # --bare skips hooks/LSP/plugin-sync that hang in headless containers.
            # claude-agent-sdk emits f"--{flag}", so the key must be the bare name
            # ("bare" -> "--bare"); "--bare" would become "----bare". Value None =
            # valueless flag. (a list raises "'list' object has no attribute 'items'".)
            # NOTE: on Claude CLI >=2.1.x, `--bare` makes the query return
            # is_error=True subtype=success (every agent call fails instantly), so
            # it is OFF by default now; re-enable with FORGE_BARE=1 on older CLIs.
            extra_args=({"bare": None} if os.environ.get("FORGE_BARE") == "1" else {}),
            cli_path=cli_path,
        )

        from kernel_agents.orchestrator.errors import error_for

        rationale = ""
        reads: list[str] = []   # files the agent Read/Grep'd this call (for the grounding gate)
        async for message in query(prompt=prompt, options=options):
            if usage is not None:
                usage.add_from_message(message)
            # Surface a swallowed usage/rate-limit failure (is_error=True even when
            # subtype=="success") as a typed error instead of returning empty text that
            # the loop mistakes for a no-op success.
            if getattr(message, "is_error", False):
                err = error_for(True, getattr(message, "subtype", None),
                                getattr(message, "result", None))
                if err is not None:
                    raise err
            if hasattr(message, "content"):
                for block in message.content:
                    if hasattr(block, "text"):
                        rationale += block.text
                    # ToolUseBlock: capture file paths touched by Read/Grep/Glob so
                    # the runner can verify the agent consulted the KB before editing.
                    name = getattr(block, "name", None)
                    inp = getattr(block, "input", None)
                    if name in ("Read", "Grep", "Glob") and isinstance(inp, dict):
                        for key in ("file_path", "path"):
                            val = inp.get(key)
                            if isinstance(val, str):
                                reads.append(val)

        # Expose this call's reads on the function object; the runner's grounding
        # gate inspects it (non-breaking — agent_fn still returns the rationale).
        agent_fn.reads_this_call = reads
        return rationale.strip()[:200] if rationale else "no rationale provided"

    agent_fn.reads_this_call = []
    return agent_fn


async def run_orchestrator(
    task_path: str | Path | None = None,
    task_yaml: str | None = None,
    config: Config | None = None,
    experiment_id: str | None = None,
    trio: bool = False,
) -> None:
    """Run the orchestrator agent on a kernel development task.

    Args:
        task_path: Path to a YAML task definition file.
        task_yaml: Raw YAML string (alternative to task_path).
        config: Runtime configuration. If None, loads from env.
        experiment_id: Resume a previous experiment.
    """
    # Select Codex before touching the Claude runtime, while leaving the
    # default Claude startup order unchanged.
    if (
        config is not None and config.provider == "codex"
    ) or (
        config is None
        and os.getenv("KERNEL_AGENTS_PROVIDER", "claude").strip().lower() == "codex"
    ):
        if config is None:
            config = Config.from_env()
        from kernel_agents.monitor.decision_timeline import DecisionTimeline
        from kernel_agents.orchestrator.codex import run_codex_orchestrator

        decisions = DecisionTimeline(config.workspace or config.experiments_dir)
        task_text = task_yaml
        if task_text is None and task_path is not None:
            try:
                task_text = Path(task_path).read_text()
            except OSError:
                task_text = ""
        decisions.record(
            "agent_call", actor="codex-orchestrator", decision="INVOKE",
            reason="starting run-mode Codex task", status="running",
            evidence={"trio": trio, "task_path": str(task_path or "")},
            content={"task_yaml": task_text},
        )
        try:
            result = await run_codex_orchestrator(
                task_path=task_path,
                task_yaml=task_yaml,
                config=config,
                experiment_id=experiment_id,
                trio=trio,
            )
        except BaseException as exc:
            decisions.record(
                "agent_call", actor="codex-orchestrator", decision="ERROR",
                reason=f"{type(exc).__name__}: {exc}", status="failed",
            )
            raise
        decisions.record(
            "agent_call", actor="codex-orchestrator", decision="RETURN",
            reason="run-mode Codex task completed", status="complete",
            evidence={"chars": len(result or "")}, content={"response": result},
        )
        return

    if trio:
        raise ValueError("kernel-agents run --trio currently requires --provider codex")

    # Lift the 600s background-task ceiling before the orchestrator spawns fellows.
    from kernel_agents.orchestrator.launch_env import ensure_bg_ceiling
    ensure_bg_ceiling(os.environ)
    # Lazy import — claude_agent_sdk may not be installed during development
    try:
        from claude_agent_sdk import ClaudeAgentOptions, query
    except ImportError:
        print(
            "Error: claude-agent-sdk is not installed.\n"
            "Install it with: pip install claude-agent-sdk",
            file=sys.stderr,
        )
        raise SystemExit(1)

    if config is None:
        config = Config.from_env()

    # Load task definition
    if task_path is not None:
        task_path = Path(task_path)
        if not task_path.exists():
            print(f"Error: Task file not found: {task_path}", file=sys.stderr)
            raise SystemExit(1)
        task_yaml = task_path.read_text()
    elif task_yaml is None:
        print("Error: Provide either task_path or task_yaml", file=sys.stderr)
        raise SystemExit(1)

    # Normalize the task's gpu_target to the effective config target. Task YAMLs
    # ship a fixed gpu_target (e.g. gfx950 / MI355X), but a run can override it
    # via --gpu-target / GPU_TARGET (e.g. gfx942 / MI300X). Rewrite the task so
    # the orchestrator + fellow prompts never see a stale architecture that
    # contradicts the actual build target.
    try:
        import yaml as _yaml_norm
        _task_doc = _yaml_norm.safe_load(task_yaml) or {}
        if _task_doc.get("gpu_target") != config.gpu_target:
            _task_doc["gpu_target"] = config.gpu_target
            task_yaml = _yaml_norm.safe_dump(_task_doc, sort_keys=False)
    except (AttributeError, TypeError, yaml.YAMLError) as e:
        print(f"  Warning: gpu_target normalization skipped ({e})", file=sys.stderr)

    # Load or create experiment
    tracker = ExperimentTracker(config.experiments_dir)
    experiment_summary = ""
    if experiment_id:
        try:
            exp = tracker.get(experiment_id)
            experiment_summary = exp.summary_table()
        except FileNotFoundError:
            print(f"Warning: Experiment {experiment_id} not found, starting fresh", file=sys.stderr)

    # Set up workspace isolation + inter-agent coordination
    workspace = None
    coordinator = None
    cwd = config.workspace or str(Path.cwd())

    if config.workspace:
        try:
            from kernel_agents.workspace.coordinator import FellowCoordinator
            from kernel_agents.workspace.repo import RepoWorkspace
            workspace = RepoWorkspace(config.workspace)
            coord_dir = Path(config.workspace) / ".kernel-agents" / "coordination"
            coordinator = FellowCoordinator(coord_dir)
            print(f"  Workspace: {config.workspace}")
            print(f"  Coordination: {coord_dir}")
        except Exception as e:  # noqa: BLE001 - optional workspace boundary
            print(f"  Warning: workspace setup failed ({e}), proceeding without isolation",
                  file=sys.stderr)

    # Build fellow agent definitions (with workspace/coordinator context if available)
    fellow_defs = build_fellow_definitions(config, workspace=workspace, coordinator=coordinator)

    # Strategy memo — read past experiments + tuning DB so the orchestrator
    # sees which backend worked on the closest prior campaign before
    # dispatching. Empty memo (no prior data) is suppressed by the prompt
    # builder; failures are swallowed because a missing memo must never
    # block dispatch.
    strategy_memo = ""
    try:
        import yaml as _yaml

        from kernel_agents.learning.architect_memo import build_strategy_memo
        _task = _yaml.safe_load(task_yaml) or {}
        strategy_memo = build_strategy_memo(
            operation=_task.get("operation", ""),
            shape=_task.get("shapes", {}).get("primary"),
            backends=_task.get("backends"),
            experiments_dir=Path(config.experiments_dir),
            tuning_db_context=None,
        )
    except Exception as e:  # noqa: BLE001 - optional strategy boundary
        print(f"  Warning: strategy memo skipped ({e})", file=sys.stderr)

    # The scout is isolated from the editor. Only its validated, normalized
    # design card is appended; raw search text never reaches this prompt.
    try:
        import yaml as _yaml_precedent

        from kernel_agents.orchestrator.precedents import (
            research_precedents,
            task_kernel_path,
        )

        precedent_task = _yaml_precedent.safe_load(task_yaml) or {}
        precedent_context = await research_precedents(
            config,
            program_md=task_yaml,
            workspace=cwd,
            kernel_path=task_kernel_path(precedent_task, cwd),
        )
        if precedent_context:
            strategy_memo = "\n\n".join(
                part for part in (strategy_memo, precedent_context) if part
            )
    except Exception as e:  # noqa: BLE001 - advisory research must fail open
        print(f"  Warning: precedent scout skipped ({e})", file=sys.stderr)

    # Build orchestrator system prompt
    system_prompt = build_system_prompt(
        gpu_target=config.gpu_target,
        task_yaml=task_yaml,
        fellow_names=list(fellow_defs.keys()),
        experiment_summary=experiment_summary,
        strategy_memo=strategy_memo,
    )

    # Build the SDK MCP server so the mcp__gpu__* names in allowed_tools
    # actually resolve. Without this, the list below is unreachable.
    from kernel_agents.mcp_server.sdk_server import build_gpu_mcp_server
    gpu_server = build_gpu_mcp_server()

    # acceptEdits auto-approves Edit/Write so the dispatched fellow can patch the
    # kernel directly. Without it, in a headless/container run the fellow's Edit
    # blocks on an unanswerable permission prompt and falls back to Bash heredocs
    # (ugly diffs), or the write-gate lapses mid-run and stalls the campaign.
    # Matches the loop-mode agent (make_agent_fn). bypassPermissions is blocked
    # under root by Claude Code's security policy, so acceptEdits is the ceiling.
    perm_mode = os.environ.get("FORGE_PERMISSION_MODE", "acceptEdits")
    options = ClaudeAgentOptions(
        system_prompt=system_prompt,
        model=config.model,
        cwd=cwd,
        mcp_servers={"gpu": gpu_server},
        # Edit/Write here too: the session allowlist must admit the tools the
        # fellow subagents (FELLOW_TOOLS) use, not only the orchestrator's own.
        allowed_tools=[
            "Read", "Edit", "Write", "Glob", "Grep", "Bash", "Agent",
            "mcp__gpu__build",
            "mcp__gpu__test",
            "mcp__gpu__bench",
            "mcp__gpu__pmc",
            "mcp__gpu__registers",
            "mcp__gpu__oracle",
            "mcp__gpu__sweep",
        ],
        permission_mode=perm_mode,
        agents=fellow_defs,
        max_turns=config.max_turns,
        thinking={"type": "enabled", "budget_tokens": 5000},
    )

    # Run the orchestrator
    print("Starting kernel development orchestrator...")
    print(f"  GPU target: {config.gpu_target}")
    print(f"  Model: {config.model}")
    print(f"  Fellows: {', '.join(fellow_defs.keys())}")
    print(f"  Max turns: {options.max_turns}")
    print()

    task_parsed = yaml.safe_load(task_yaml) or {}
    task_id = task_parsed.get("task_id", "unknown")
    prompt = f"Execute this kernel development task:\n\n```yaml\n{task_yaml}\n```"

    # AgentStatus instrumentation — populates workspace/agent_status.json +
    # workspace/agent_logs/*.log so the dashboard, `tail` subcommand, and
    # Claude Code Monitor all see structured per-agent events.
    status = None
    if config.workspace:
        try:
            from kernel_agents.monitor.agent_status import AgentStatus
            status = AgentStatus(config.workspace)
            status.update_agent("orchestrator", "running",
                                f"starting task {task_id}", extra={"stage": "plan"})
            for fn in fellow_defs:
                status.update_agent(fn, "idle", "registered")
        except Exception as e:  # noqa: BLE001 - optional monitor boundary
            print(f"  Warning: AgentStatus init failed ({e})", file=sys.stderr)

    def _infer_agent(tool_name: str, tool_input: dict) -> str:
        if tool_name == "Agent":
            sub = (tool_input or {}).get("subagent_type") or "fellow"
            return sub
        if tool_name.startswith("mcp__gpu__"):
            return "gpu-tools"
        return "orchestrator"

    # keep-best: run mode has no revert, so the kernel on disk at exit can be slower
    # than the best it measured (the agent may drift or be killed mid-edit). Track the
    # fastest *verified* kernel via the bench hook and restore it after the run.
    from pathlib import Path as _Path

    from kernel_agents.mcp_server import server as _mcp_server
    from kernel_agents.orchestrator.best_tracker import BestKernelTracker
    _kernel_rel = (task_parsed.get("paths") or {}).get("kernel")
    _kernel_path = (_Path(cwd) / _kernel_rel) if _kernel_rel else None
    # Snapshot the best beside the kernel so a hard kill / hang (which bypasses the exit-time
    # restore below) still leaves it recoverable via BestKernelTracker.recover(...).
    _snapshot_path = f"{_kernel_path}.best" if _kernel_path is not None else None
    _best = BestKernelTracker(snapshot_path=_snapshot_path)

    def _on_bench(res):
        try:
            if _kernel_path and _kernel_path.exists() and isinstance(res, dict) and res.get("success"):
                _best.record(_kernel_path.read_text(), res.get("median_ms"))
        except Exception as e:  # noqa: BLE001 - benchmark hook isolation
            print(f"  Warning: keep-best record failed ({e})", file=sys.stderr)

    if _kernel_path is not None:
        _mcp_server.set_bench_result_hook(_on_bench)

    try:
        async for message in query(prompt=prompt, options=options):
            if hasattr(message, "content"):
                for block in message.content:
                    if hasattr(block, "text"):
                        print(block.text, end="", flush=True)
                    elif status is not None and block.__class__.__name__ == "ToolUseBlock":
                        tname = getattr(block, "name", "?")
                        tin = getattr(block, "input", {}) or {}
                        agent = _infer_agent(tname, tin)
                        # Keep the action line short — avoids flooding the stream.
                        if tname == "Agent":
                            action = f"dispatched: {str(tin.get('description', ''))[:80]}"
                        elif tname.startswith("mcp__gpu__"):
                            kind = tname.split("__", 2)[-1]
                            action = f"{kind}: {str(tin)[:80]}"
                        else:
                            action = f"{tname}: {str(tin)[:80]}"
                        try:
                            status.update_agent(agent, "working", action)
                        except Exception as e:  # noqa: BLE001 - optional monitor boundary
                            print(f"  Warning: status update failed ({e})", file=sys.stderr)
            elif hasattr(message, "result"):
                print(f"\n{'='*60}")
                print(f"Orchestrator completed: {message.subtype}")
                if hasattr(message, "result"):
                    print(message.result)
                if status is not None:
                    try:
                        status.update_agent("orchestrator", "stopped",
                                            f"completed: {message.subtype}",
                                            extra={"stage": "done"})
                    except Exception as e:  # noqa: BLE001 - optional monitor boundary
                        print(f"  Warning: status update failed ({e})", file=sys.stderr)
    finally:
        # Always clear the module-global hook, even on error, so a crashed run can't leave a
        # stale tracker recording into the next run's benches (and leaking the kernel source).
        if _kernel_path is not None:
            _mcp_server.set_bench_result_hook(None)

    # keep-best: restore the fastest verified kernel (run mode has no revert), so we
    # never ship a kernel that drifted below the best we measured during the run.
    if _kernel_path is not None and _best.has_best:
        try:
            _best.restore_to(_kernel_path)
            print(f"\n[keep-best] restored best-verified kernel "
                  f"({_best.best_ms:.4f} ms) -> {_kernel_path}")
            # Clean exit reached: the sidecar has served its purpose; drop it so a
            # later run can't recover a stale best.
            if _snapshot_path:
                try:
                    os.remove(_snapshot_path)
                except OSError:
                    pass
        except Exception as e:  # noqa: BLE001 - preserve best-effort shutdown
            print(f"\n[keep-best] restore failed: {e}", file=sys.stderr)
