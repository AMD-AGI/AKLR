# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""CLI entry point for kernel-agents."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import click

from kernel_agents.config import Config

_PROVIDER_CHOICE = click.Choice(["claude", "codex"], case_sensitive=False)


def _agent_config(
    *,
    provider: str | None = None,
    model: str | None = None,
    **overrides,
) -> Config:
    """Build config without ever sending one provider's model to the other."""
    effective_provider = (
        provider or os.getenv("KERNEL_AGENTS_PROVIDER", "claude")
    ).strip().lower()
    if provider is not None:
        overrides["provider"] = effective_provider
    if model:
        overrides["codex_model" if effective_provider == "codex" else "model"] = model
    return Config.from_env(**overrides)


@click.group()
@click.version_option(package_name="kernelforge")
def main():
    """Kernel Agents — Agentic GPU kernel development system."""


@main.command()
@click.argument("task_file", type=click.Path(exists=True))
@click.option("--provider", type=_PROVIDER_CHOICE, default=None,
              help="Agent provider (default: KERNEL_AGENTS_PROVIDER or claude)")
@click.option("--model", default=None, help="Override model for the selected provider")
@click.option("--gpu-target", default=None, help="Override GPU target (e.g., gfx950)")
@click.option("--workspace", default=None, help="Kernel workspace directory")
@click.option("--max-turns", default=None, type=int,
              help="Max Claude agent turns (Codex uses its timeout)")
@click.option("--lean/--full-context", "lean_mode", default=None,
              help="Use token-lean prompt budgets for autonomous agent context")
@click.option("--patch-only/--direct-edit", "patch_only", default=None,
              help="Codex emits a unified diff; KernelForge host applies it")
@click.option("--trio/--no-trio", default=False,
              help="Use a Codex multi-agent team (read-only specialists, one Builder, Reviewer)")
@click.option("--resume", default=None, help="Resume experiment by ID")
def run(
    task_file,
    provider,
    model,
    gpu_target,
    workspace,
    max_turns,
    lean_mode,
    patch_only,
    trio,
    resume,
):
    """Run a kernel development task.

    TASK_FILE is a YAML file defining the kernel to develop.

    Example:
        kernel-agents run tasks/sla_bwd_attention.yaml
    """
    overrides = {}
    if gpu_target:
        overrides["gpu_target"] = gpu_target
    if workspace:
        overrides["workspace"] = workspace
    if max_turns:
        overrides["max_turns"] = max_turns
    if lean_mode is not None:
        overrides["lean_mode"] = lean_mode
    if patch_only is not None:
        overrides["codex_patch_only"] = patch_only

    config = _agent_config(provider=provider, model=model, **overrides)
    if config.provider == "codex" and max_turns is not None:
        click.echo(
            "Warning: Codex CLI has no max-turns option; using "
            f"KERNEL_AGENTS_CODEX_TIMEOUT_SEC={config.codex_timeout_sec} instead.",
            err=True,
        )

    from kernel_agents.orchestrator import run_orchestrator

    asyncio.run(run_orchestrator(
        task_path=task_file,
        config=config,
        experiment_id=resume,
        trio=trio,
    ))


@main.command("roofline")
@click.argument("task_file", type=click.Path(exists=True, dir_okay=False))
@click.option("--bench-output", type=click.Path(exists=True, dir_okay=False),
              help="Optional captured benchmark stdout/stderr")
@click.option("--gpu-target", default=None, help="Override GPU target")
@click.option("--json-out", type=click.Path(dir_okay=False),
              help="Write the full roofline ledger")
def roofline_cmd(task_file, bench_output, gpu_target, json_out):
    """Build a scope-aware roofline ledger for TASK_FILE.

    GEMM work is inferred from M/N/K. Sparse-MLA work and device coverage are
    inferred from its primary shape, but gathered bytes remain diagnostic until
    a measured/compulsory traffic ledger is supplied. A complete
    ``roofline_model`` may describe sequential or overlapping stages and
    workload-matched hardware ceilings.
    """
    import yaml

    from kernel_agents.pipeline.kernel_roofline import (
        analyze_kernel_task,
        compact_summary,
    )

    task = yaml.safe_load(Path(task_file).read_text())
    if not isinstance(task, dict):
        raise click.ClickException("task YAML must contain a mapping")
    captured = Path(bench_output).read_text(errors="replace") if bench_output else ""
    assessment = analyze_kernel_task(
        task,
        benchmark_output=captured,
        gpu_target=gpu_target or str(task.get("gpu_target") or ""),
    )
    click.echo(compact_summary(assessment))
    click.echo(json.dumps(assessment, indent=2))
    if json_out:
        output = Path(json_out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(assessment, indent=2) + "\n")


@main.command("list")
@click.option("--dir", "experiments_dir", default=None, help="Experiments directory")
def list_experiments(experiments_dir):
    """List all experiments."""
    config = Config.from_env()
    exp_dir = experiments_dir or config.experiments_dir

    from kernel_agents.tracker import ExperimentTracker

    tracker = ExperimentTracker(exp_dir)
    experiments = tracker.list_experiments()

    if not experiments:
        click.echo("No experiments found.")
        return

    click.echo(f"{'ID':<10} {'Backend':<10} {'Task':<26} {'Best ms':<10} {'Speedup':<9} {'Status':<10}")
    click.echo("-" * 78)
    for exp in experiments:
        best = exp.best_iteration()
        best_ms = f"{best.wall_ms:.3f}" if best and best.wall_ms else "—"
        speedup = exp.speedup_vs_baseline()
        speedup_s = f"{speedup:.2f}×" if speedup else "—"
        status = "GREEN" if exp.is_gate_met() else ("PLATEAU" if exp.is_plateaued() else "active")
        click.echo(
            f"{exp.experiment_id:<10} {exp.backend:<10} "
            f"{exp.task_id[:26]:<26} {best_ms:<10} {speedup_s:<9} {status:<10}"
        )


@main.command()
@click.argument("experiment_id")
@click.option("--dir", "experiments_dir", default=None, help="Experiments directory")
def show(experiment_id, experiments_dir):
    """Show detailed experiment results."""
    config = Config.from_env()
    exp_dir = experiments_dir or config.experiments_dir

    from kernel_agents.tracker import ExperimentTracker

    tracker = ExperimentTracker(exp_dir)
    try:
        click.echo(tracker.summary(experiment_id))
    except FileNotFoundError:
        click.echo(f"Experiment not found: {experiment_id}", err=True)
        raise SystemExit(1)


@main.command("usage")
@click.option("--dir", "experiments_dir", default=None, help="Experiments directory")
@click.option("--json", "as_json", is_flag=True, help="Print machine-readable JSON")
def usage_report(experiments_dir, as_json):
    """Report token cost per candidate and per retained candidate."""
    from kernel_agents.pipeline.usage_report import (
        format_usage,
        load_usage_records,
        summarize_usage,
    )

    config = Config.from_env()
    summary = summarize_usage(
        load_usage_records(experiments_dir or config.experiments_dir)
    )
    if as_json:
        click.echo(json.dumps(summary, indent=2))
    else:
        click.echo(format_usage(summary))
        click.echo("Outcomes: " + json.dumps(summary["outcomes"], sort_keys=True))


@main.command()
@click.option("--backend", default=None,
              help="Show knowledge for a specific backend (flydsl, hip, triton)")
@click.option("--dir", "kb_dir", default=None, help="Knowledge base directory")
@click.option("--audit", is_flag=True,
              help="Validate the three-tier layout instead of dumping content")
def knowledge(backend, kb_dir, audit):
    """Show loaded knowledge base content (or --audit its structure)."""
    config = Config.from_env()
    kb_path = kb_dir or config.knowledge_dir

    from kernel_agents.knowledge import (
        audit_knowledge_base,
        load_knowledge,
        load_knowledge_for_backend,
    )

    if audit:
        report = audit_knowledge_base(kb_path)
        click.echo("Knowledge base audit (three-tier layout)\n")
        click.echo(f"  Injected knowledge: {report.reachable_md_count} reachable .md")
        for name in sorted(report.backends):
            click.echo(f"    {name}/  {len(report.backends[name])} files")
        click.echo(f"  Reference corpus: {len(report.reference)} subtree(s)")
        for name in sorted(report.reference):
            n, nbytes = report.reference[name]
            click.echo(f"    reference/{name}/  {n} files, {nbytes:,} B")
        if report.orphans:
            click.echo(f"\n  ⚠ {len(report.orphans)} ORPHAN file(s) "
                       "(inside an injected dir but unreachable by the loader):")
            for o in report.orphans:
                click.echo(f"    - {o}")
        if report.unknown_dirs:
            click.echo(f"\n  ⚠ Unrecognised top-level dir(s): {report.unknown_dirs}")
        if not report.orphans and not report.unknown_dirs:
            click.echo("\n  ✓ layout clean — every injected dir is flat *.md")
        else:
            sys.exit(1)
    elif backend:
        content = load_knowledge_for_backend(backend, kb_path)
        click.echo(content)
    else:
        kb = load_knowledge(kb_path)
        click.echo(f"Knowledge base: {len(kb)} files loaded\n")
        for key in sorted(kb.keys()):
            lines = kb[key].count("\n") + 1
            click.echo(f"  {key} ({lines} lines)")


@main.command()
def fellows():
    """List available fellow agents and their descriptions."""
    config = Config.from_env()

    from kernel_agents.fellows import build_fellow_definitions

    defs = build_fellow_definitions(config)
    for name, defn in defs.items():
        click.echo(f"\n{name}")
        click.echo(f"  {defn.description}")


@main.command()
def status():
    """Show system status (RTK, GPU, knowledge base)."""
    from kernel_agents import rtk
    from kernel_agents.knowledge import load_knowledge, skill_status

    config = Config.from_env()

    click.echo("Kernel Agents Status")
    click.echo(f"  GPU target: {config.gpu_target}")
    if config.provider == "codex":
        click.echo(f"  Agent provider: {config.provider}")
        click.echo(f"  Model: {config.effective_model}")
    else:
        # Preserve the legacy Claude status output exactly.
        click.echo(f"  Model: {config.model}")
    click.echo(f"  Workspace: {config.workspace or '(not set)'}")
    if config.provider == "codex":
        try:
            from kernel_agents.orchestrator.codex import _resolve_codex_cli

            click.echo(f"  Codex CLI: {_resolve_codex_cli(config.codex_cli)}")
        except RuntimeError as exc:
            click.echo(f"  Codex CLI: unavailable ({exc})")

    # RTK status
    if rtk.is_available():
        click.echo("  RTK: installed (60-90% token savings active)")
    else:
        click.echo("  RTK: not found (install from https://github.com/rtk-ai/rtk)")

    # Knowledge base
    kb = load_knowledge(config.knowledge_dir)
    click.echo(f"  Knowledge base: {len(kb)} files")

    # Skills (scraped ROCm docs per backend)
    skills = skill_status(config.skills_dir)
    if skills:
        total_refs = sum(s["reference_files"] for s in skills.values())
        n_present = sum(1 for s in skills.values() if s["skill_md_present"])
        click.echo(
            f"  Skills: {n_present}/{len(skills)} present "
            f"({total_refs} reference docs @ {config.skills_dir})"
        )
    else:
        click.echo(f"  Skills: not installed ({config.skills_dir})")

    # Experiments
    from kernel_agents.tracker import ExperimentTracker
    tracker = ExperimentTracker(config.experiments_dir)
    exps = tracker.list_experiments()
    click.echo(f"  Experiments: {len(exps)}")


# ─── Skills (rocm-docs-markdown integration) ───

@main.group()
def skills():
    """Manage the rocm-docs-markdown skill pack (scraped ROCm/HIP/Triton/FlyDSL docs).

    The skill pack is a peer repository — kept separate so docs can evolve on
    their own release cadence. By default it lives as a sibling to this repo at
    ../rocm-docs-markdown/. Override with $KERNEL_AGENTS_SKILLS_DIR or
    --skills-dir. See `kernel-agents skills info` for the full wiring.
    """


@skills.command("status")
def skills_status_cmd():
    """Show which skills are present + how many reference pages each has."""
    from kernel_agents.knowledge import skill_status
    cfg = Config.from_env()
    click.echo(f"skills_dir = {cfg.skills_dir}")
    s = skill_status(cfg.skills_dir)
    if not s:
        click.echo("  (not installed — run `kernel-agents skills bootstrap`)")
        return
    for backend, info in s.items():
        md = "✓" if info["skill_md_present"] else "✗"
        refs = info["reference_files"]
        click.echo(f"  {backend:12s} SKILL.md={md}  references={refs:4} files")


@skills.command("bootstrap")
@click.option(
    "--url",
    default="https://github.com/JohnQinAMD/rocm-docs-markdown.git",
    help="Git URL of the rocm-docs-markdown repo",
)
@click.option(
    "--rescrape",
    is_flag=True,
    help="Also run ./scrape_rocm_docs.py for each backend after clone",
)
def skills_bootstrap_cmd(url: str, rescrape: bool):
    """Clone rocm-docs-markdown to the expected sibling location.

    Idempotent: if the target exists, skips the clone and optionally re-scrapes.
    """
    import subprocess
    cfg = Config.from_env()
    target = cfg.skills_dir
    if target.exists():
        click.echo(f"✓ already present: {target}")
    else:
        click.echo(f"Cloning {url} → {target} …")
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", url, str(target)],
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            raise click.ClickException(f"git clone failed: {exc}") from exc

    if rescrape:
        scraper = target / "scrape_rocm_docs.py"
        if not scraper.exists():
            raise click.ClickException(f"scraper not found at {scraper}")
        for preset in ("hip", "triton", "flydsl"):
            click.echo(f"\n--- re-scraping {preset} ---")
            subprocess.run([str(scraper), preset], cwd=str(target), check=False)

    # Re-show status
    skills_status_cmd.callback()  # type: ignore[misc]


@skills.command("update")
def skills_update_cmd():
    """git-pull the skills repo and re-run scrapers for freshness."""
    import subprocess
    cfg = Config.from_env()
    target = cfg.skills_dir
    if not target.exists() or not (target / ".git").exists():
        raise click.ClickException(
            f"not a git checkout: {target} — run `kernel-agents skills bootstrap` first"
        )
    click.echo(f"Pulling {target} …")
    subprocess.run(["git", "-C", str(target), "pull", "--ff-only"], check=True)
    skills_status_cmd.callback()  # type: ignore[misc]


@skills.command("sync")
@click.option("--backend", default=None,
              help="Only this backend (else all in the registry)")
@click.option("--ref", default=None, help="Branch/tag to fetch (default: repo default)")
def skills_sync_cmd(backend, ref):
    """Fetch each library's OWN skills from its upstream repo into the cache.

    This is the preferred, always-fresh source — a fellow uses it (after the live
    workspace checkout) before the pinned vendored pack. Shallow sparse clones, so
    it is small and fast. Fail-soft: unreachable/private repos are just skipped.
    """
    from kernel_agents.knowledge import load_upstream_registry, sync_upstream_skill
    cfg = Config.from_env()
    registry = load_upstream_registry(cfg.knowledge_dir)
    backends = [backend] if backend else sorted(registry)
    cache = cfg.skills_cache_dir
    click.echo(f"Syncing upstream skills → {cache}\n")
    ok = 0
    for b in backends:
        r = sync_upstream_skill(b, cache, ref=ref, registry=registry)
        mark = "✓" if r.ok else ("–" if r.status == "no_upstream" else "✗")
        detail = (r.head or "")[:12] if r.ok else r.status
        click.echo(f"  {mark} {b:12s} {detail}")
        ok += int(r.ok)
    click.echo(f"\n{ok}/{len(backends)} synced. Fellows use these before the vendored pack.")


@skills.command("info")
def skills_info_cmd():
    """Explain the rocm-docs-markdown ↔ kernel-agents wiring."""
    cfg = Config.from_env()
    click.echo(f"""
Skills wiring
─────────────
Location  : {cfg.skills_dir}
Override  : KERNEL_AGENTS_SKILLS_DIR=/some/other/path
Upstream  : https://github.com/JohnQinAMD/rocm-docs-markdown
Design    : sibling repo (NOT a submodule) — docs version on their own cadence

Data flow :
    <backend>_skill/SKILL.md  ──┐
    <backend>_skill/references/  │  build_skill_context(backend, skills_dir)
                                 └─► <skill>…</skill> spliced into fellow's system prompt
                                     (fellow uses Read/Grep at runtime to pull refs)

Commands  :
    kernel-agents skills status       Show present/missing skills
    kernel-agents skills bootstrap    Clone the peer repo
    kernel-agents skills update       git pull the peer repo
    kernel-agents skills info         This message
""")


# ─── Iteration loop commands ───

def _task_target_ms(task: dict) -> float | None:
    """Extract a numeric wall-clock target (ms) from a task's `targets` block.

    Task YAMLs are inconsistent — some use `wall_ms`, others `wall_ms_decode` /
    `wall_ms_prefill`, and many express targets as prose or speedup ratios that
    can't serve as a wall_ms gate. Prose/ratio targets return None and rely on
    the loop's auto-measured baseline for speedup reporting instead.
    """
    targets = task.get("targets") or {}
    for key in ("wall_ms", "wall_ms_decode", "wall_ms_prefill"):
        v = targets.get(key)
        if isinstance(v, (int, float)):
            return float(v)
    return None


@main.command("loop")
@click.argument("task_file", type=click.Path(exists=True))
@click.option("--kernel", required=True, help="Path to kernel file to optimize")
@click.option("--driver", required=True, help="Path to test/bench driver script")
@click.option("--workspace", "workspace_dir", default=None, help="Git workspace for kernel (default: kernel file's parent repo)")
@click.option("--git-branch", default="kernel-agent-optimize",
              help="Existing or new workspace branch used by the loop")
@click.option("--max-iters", default=100, help="Max iterations (default: 100)")
@click.option("--max-hours", default=8.0, help="Max runtime hours (default: 8.0)")
@click.option(
    "--iteration-timeout-sec",
    default=300,
    type=click.IntRange(min=60),
    help="Agent/validation budget per iteration in seconds (default: 300)",
)
@click.option("--target-ms", default=None, type=float, help="Target wall_ms gate")
@click.option("--agent/--no-agent", default=True, help="Enable/disable agent-driven modifications (default: enabled)")
@click.option("--trio/--no-trio", default=False, help="Trio mode: Builder + Design Critic + Impl Critic collaborate per iteration (default: off)")
@click.option("--fellow", default=None, help="Fellow to use for modifications (triton-fellow, flydsl-fellow or hip-fellow)")
@click.option("--provider", type=_PROVIDER_CHOICE, default=None,
              help="Agent provider (default: KERNEL_AGENTS_PROVIDER or claude)")
@click.option("--model", default=None, help="Override model for the agent")
@click.option("--lean/--full-context", "lean_mode", default=None,
              help="Use token-lean prompt budgets for autonomous agent context")
@click.option("--patch-only/--direct-edit", "patch_only", default=None,
              help="Codex emits a unified diff; KernelForge host applies it")
@click.option("--warm-start/--no-warm-start", default=True,
              help="Phase 2: anchor to the known-good tuning-DB config (default: on)")
@click.option("--keep-reverify-repeats", default=None, type=click.IntRange(min=1),
              help="KEEP-before-reverify sample count for noisy short kernels")
@click.option("--require-keep-reverify/--allow-partial-keep-reverify",
              "require_keep_reverify", default=None,
              help="Reject KEEP if the configured reverify sample count is incomplete")
@click.option("--enforce-grounding", is_flag=True, default=False,
              help="Phase 1: revert an edit that skipped the backend pitfalls/gpu_arch (default: advisory)")
@click.option("--config-env-var", default=None,
              help="Env var the driver reads for a config override (enables warm-start apply)")
@click.option("--explore", is_flag=True, default=False,
              help="Valley-crossing — hold worse/broken steps to land a rewrite (split-K). "
                   "Never regresses the shipped result. Default off = greedy never-regress loop.")
@click.option("--explore-budget", default=3, type=int,
              help="Max consecutive worse/broken steps to hold before rolling back (default: 3)")
@click.option("--explore-stop-after-rollbacks", default=2, type=int,
              help="After N consecutive explore rollbacks near the optimum, switch lever family "
                   "instead of opening another same-basin plan (0 disables; default: 2)")
def loop(task_file, kernel, driver, max_iters, max_hours, iteration_timeout_sec,
         target_ms, workspace_dir, git_branch, agent, trio, fellow, provider, model, lean_mode, patch_only, warm_start,
         keep_reverify_repeats, require_keep_reverify, enforce_grounding, config_env_var, explore, explore_budget,
         explore_stop_after_rollbacks):
    """Run autonomous iteration loop (autoresearch-style).

    Iterates: agent proposes change → commit → validate (5-stage) → bench → keep/revert.
    Runs overnight with automatic plateau detection.

    Example:
        kernel-agents loop tasks/sla_bwd_attention.yaml \\
            --kernel src/sla_bwd.py \\
            --driver tests/test_sla_bwd.py \\
            --target-ms 85.0 \\
            --max-hours 8

    Without agent (pipeline validation only):
        kernel-agents loop tasks/sla_bwd_attention.yaml \\
            --kernel src/sla_bwd.py --driver tests/test_sla_bwd.py --no-agent
    """
    import yaml

    overrides = {}
    if lean_mode is not None:
        overrides["lean_mode"] = lean_mode
    if patch_only is not None:
        overrides["codex_patch_only"] = patch_only
    config = _agent_config(provider=provider, model=model, **overrides)
    task_yaml = Path(task_file).read_text()
    task = yaml.safe_load(task_yaml)
    profiling = task.get("profiling") or {}

    from kernel_agents.loop import IterationLoop
    from kernel_agents.loop.runner import IterationConfig
    from kernel_agents.pipeline.driver_contract import CorrectnessSpec
    from kernel_agents.tracker import ExperimentTracker

    kernel_abs = str(Path(kernel).resolve())
    driver_abs = str(Path(driver).resolve())
    if workspace_dir is None:
        import subprocess
        try:
            ws = subprocess.run(
                ["git", "rev-parse", "--show-toplevel"],
                cwd=str(Path(kernel_abs).parent),
                capture_output=True, text=True,
                check=False,
            )
            workspace_dir = ws.stdout.strip() if ws.returncode == 0 else str(Path(kernel_abs).parent)
        except (OSError, subprocess.SubprocessError):
            workspace_dir = str(Path(kernel_abs).parent)
    if config.provider == "codex":
        config.workspace = str(Path(workspace_dir).resolve())

    backend = (
        (fellow or "").split("-")[0]
        if fellow
        else (task.get("backends") or [""])[0]
    )
    fellow_name = fellow or (f"{backend}-fellow" if backend else "")
    iter_config = IterationConfig(
        kernel_file=kernel_abs,
        driver_script=driver_abs,
        shapes=task.get("shapes", {}),
        correctness=CorrectnessSpec.from_task(task),
        sweep_max_regression_pct=(task.get("targets") or {}).get(
            "sweep_max_regression_pct"
        ),
        roofline_task=task,
        target_wall_ms=target_ms or _task_target_ms(task),
        baseline_wall_ms=(task.get("targets") or {}).get("baseline_wall_ms"),
        snr_threshold=(task.get("targets") or {}).get("snr_db", 30.0),
        max_iterations=max_iters,
        max_time_hours=max_hours,
        time_per_iteration_sec=iteration_timeout_sec,
        noise_floor_pct=float(task.get("noise_floor_pct", 2.0)),
        keep_reverify_repeats=int(
            keep_reverify_repeats or task.get("keep_reverify_repeats", 1)
        ),
        keep_reverify_required=(
            bool(require_keep_reverify)
            if require_keep_reverify is not None
            else bool(task.get("keep_reverify_required", False))
        ),
        git_branch=git_branch,
        workspace_dir=workspace_dir,
        backend=backend,
        fellow=fellow_name,
        warm_start=warm_start,
        enforce_grounding=enforce_grounding,
        config_env_var=config_env_var,
        explore_mode=explore,
        explore_budget=explore_budget,
        explore_stop_after_rollbacks=explore_stop_after_rollbacks,
        pmc_execution_mode=profiling.get("execution", "host"),
        pmc_counter_set=profiling.get("counter_set", "standard"),
        pmc_kernel_filter=profiling.get("kernel_filter"),
        pmc_required=bool(profiling.get("required", False)),
        pmc_environment=profiling.get("environment") or {},
    )

    tracker = ExperimentTracker(config.experiments_dir)
    loop_runner = IterationLoop(iter_config, tracker, config)

    agent_fn = None
    usage = None
    if agent:
        from kernel_agents.loop.program import generate_program_md
        from kernel_agents.orchestrator.agent import make_agent_fn
        from kernel_agents.orchestrator.precedents import research_precedents
        from kernel_agents.tracker import UsageAccumulator

        usage = UsageAccumulator()

        program_md = generate_program_md(task_yaml, config.knowledge_dir)

        pre_task_context = ""
        precedent_context = asyncio.run(research_precedents(
            config,
            program_md=program_md,
            workspace=workspace_dir,
            kernel_path=kernel_abs,
            usage=usage,
        ))
        if precedent_context:
            pre_task_context = "\n\n".join(
                part for part in (precedent_context, pre_task_context) if part
            )

        if trio:
            from kernel_agents.orchestrator.trio import make_trio_agent_fn
            agent_fn = make_trio_agent_fn(
                config=config,
                program_md=program_md,
                fellow_name=fellow_name,
                pre_task_context=pre_task_context,
                driver_script=driver_abs,
                primary_shape=task.get("shapes", {}).get("primary", {}),
                usage=usage,
            )
            if config.provider == "codex":
                click.echo(
                    "Trio mode enabled: Builder + Design Critic + Impl Critic "
                    f"(codex: {config.effective_model})")
            else:
                click.echo(
                    "Trio mode enabled: Builder + Design Critic + Impl Critic "
                    f"({config.model})")
        else:
            agent_fn = make_agent_fn(
                config=config,
                program_md=program_md,
                fellow_name=fellow_name,
                pre_task_context=pre_task_context,
                usage=usage,
            )
            if config.provider == "codex":
                click.echo(
                    f"Agent enabled: {fellow_name} "
                    f"(codex: {config.effective_model})")
            else:
                click.echo(
                    f"Agent enabled: {fellow_name} "
                    f"({config.model})")

    asyncio.run(loop_runner.run(agent_fn=agent_fn, usage=usage))


@main.command("forge-loop")
@click.option("--kernel", required=True, help="Path to kernel file to optimize")
@click.option("--driver", required=True, help="Path to test/bench driver script")
@click.option("--workspace", "workspace_dir", required=True, help="Git workspace dir")
@click.option("--shapes-json", default="{}", help="JSON dict: {primary, minimal, validation}")
@click.option("--cheap-shapes-json", default="",
              help="Optional early-gate JSON dict: {primary, minimal, validation}")
@click.option("--cheap-gate-min-improvement-pct", default=2.0, type=float,
              help="Required cheap-gate speedup over current best before full validation/PMC")
@click.option("--cheap-gate-max-correctness-stage", default=2,
              type=click.IntRange(min=1, max=5),
              help="Highest correctness stage to run before the cheap speed gate")
@click.option("--snr-threshold", default=30.0, type=float)
@click.option("--max-iters", default=8, type=int)
@click.option("--max-hours", default=0.5, type=float)
@click.option("--git-branch", default="kernel-agent-optimize")
@click.option("--gpu-target", default=None, help="gfx target (also exported to env)")
@click.option("--fellow", default="triton-fellow")
@click.option("--provider", type=_PROVIDER_CHOICE, default=None,
              help="Agent provider (default: KERNEL_AGENTS_PROVIDER or claude)")
@click.option("--model", default=None, help="Override model for the selected provider")
@click.option("--lean/--full-context", "lean_mode", default=None,
              help="Use token-lean prompt budgets for autonomous agent context")
@click.option("--patch-only/--direct-edit", "patch_only", default=None,
              help="Codex emits a unified diff; KernelForge host applies it")
@click.option("--noise-floor-pct", default=2.0, type=float,
              help="Minimum percent improvement required before KEEP")
@click.option("--keep-reverify-repeats", default=1, type=click.IntRange(min=1),
              help="KEEP-before-reverify sample count for noisy short kernels")
@click.option("--require-keep-reverify/--allow-partial-keep-reverify",
              "require_keep_reverify", default=False,
              help="Reject KEEP if the configured reverify sample count is incomplete")
@click.option("--small-change-escalate-after", default=2, type=click.IntRange(min=0),
              help="After N small correct-but-slow edits, require a structural rewrite (0 disables)")
@click.option("--small-change-max-diff-lines", default=40, type=click.IntRange(min=1),
              help="Changed-line threshold used to classify local tweaks")
@click.option("--require-structural-rewrite", is_flag=True,
              help="Start this run by rejecting local-tweak diffs before validation")
@click.option("--pmc-execution-mode", default="host",
              type=click.Choice(["host", "harness"]),
              help="Run rocprofv3 on the host or delegate profiling to the driver harness")
@click.option("--pmc-counter-set", default="standard",
              help="PMC counter set to collect: standard, full, memory, compute, lds, waves, tcc_cache, tcc_dram")
@click.option("--task-card-file", default=None, type=click.Path(exists=True),
              help="Short first-principles task card to prepend to program.md")
@click.option("--require-task-card/--allow-missing-task-card",
              "require_task_card", default=None,
              help="Require a first-principles task card before launching Forge")
@click.option("--program-md-file", default=None, help="Path to rendered program.md")
@click.option("--experiments-dir", required=True, help="Where to write forge_experiments")
@click.option("--result-json", default=None, help="Write the result dict here (also printed)")
def forge_loop(kernel, driver, workspace_dir, shapes_json, cheap_shapes_json,
               cheap_gate_min_improvement_pct, cheap_gate_max_correctness_stage,
               snr_threshold, max_iters, max_hours, git_branch, gpu_target,
               fellow, provider, model, lean_mode, patch_only, noise_floor_pct,
               keep_reverify_repeats,
               require_keep_reverify, small_change_escalate_after,
               small_change_max_diff_lines, require_structural_rewrite,
               pmc_execution_mode, pmc_counter_set, task_card_file,
               require_task_card, program_md_file, experiments_dir, result_json):
    """Run ONE Forge IterationLoop as a standalone subprocess (CLI-ized fellow).

    This is the subprocess entry a KernelForge host runner can launch so the
    LLM-driven loop runs in an isolated, hard-killable process instead of
    in-process. The host owns worktree prep/export/restore; this command owns
    only baseline -> agent -> validate -> bench -> keep.
    Emits a JSON result dict (baseline_ms / best_ms / improved / experiment_id)
    to stdout, sentinel-wrapped so the caller can parse it from mixed output.
    """
    import os
    import subprocess

    def _git_stdout(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", workspace_dir, *args],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    def _git_clean() -> bool:
        return not _git_stdout("status", "--porcelain")

    def _revert_new_commits(start_head: str | None) -> tuple[bool, str]:
        if not start_head:
            return False, "no start HEAD captured"
        try:
            head = _git_stdout("rev-parse", "HEAD")
            if head == start_head:
                return False, "HEAD unchanged"
            if not _git_clean():
                return False, "worktree has uncommitted changes"
            commits = _git_stdout(
                "rev-list", "--reverse", f"{start_head}..HEAD"
            ).splitlines()
            if not commits:
                return False, "no commits to revert"
            for commit in reversed(commits):
                subprocess.run(
                    ["git", "-C", workspace_dir, "revert", "--no-edit", commit],
                    check=True,
                )
            return True, f"reverted {len(commits)} commit(s)"
        except Exception as exc:  # noqa: BLE001 - result json carries details
            return False, f"restore failed: {type(exc).__name__}: {exc}"

    start_head = None
    try:
        start_head = _git_stdout("rev-parse", "HEAD")
    except (OSError, subprocess.SubprocessError):
        start_head = None
    loop_runner = None
    usage = None
    run_error: BaseException | None = None
    restore_performed = False
    restore_reason = ""
    overrides = {}
    try:
        if gpu_target:
            overrides["gpu_target"] = gpu_target
            os.environ["GPU_TARGET"] = gpu_target
        if lean_mode is not None:
            overrides["lean_mode"] = lean_mode
        if patch_only is not None:
            overrides["codex_patch_only"] = patch_only
        config = _agent_config(
            provider=provider, model=model, workspace=workspace_dir, **overrides)
        config.experiments_dir = Path(experiments_dir)
        config.experiments_dir.mkdir(parents=True, exist_ok=True)
        if require_task_card is None:
            require_task_card = os.getenv(
                "KERNEL_AGENTS_REQUIRE_TASK_CARD", "1"
            ).strip().lower() not in {"0", "false", "no", "off"}

        shapes = json.loads(shapes_json) if shapes_json else {}
        cheap_shapes = json.loads(cheap_shapes_json) if cheap_shapes_json else None
        per_iter = max(60, int(max_hours * 3600) // max(1, max_iters))

        from kernel_agents.loop import IterationLoop
        from kernel_agents.loop.runner import IterationConfig
        from kernel_agents.orchestrator.agent import make_agent_fn
        from kernel_agents.orchestrator.prompt_budget import (
            validate_first_principles_task_card,
        )
        from kernel_agents.tracker import ExperimentTracker

        backend = fellow.removesuffix("-fellow")
        iter_config = IterationConfig(
            kernel_file=kernel,
            driver_script=driver,
            shapes=shapes,
            roofline_task={"operation": Path(kernel).stem, "shapes": shapes},
            cheap_shapes=cheap_shapes,
            cheap_gate_min_improvement_pct=cheap_gate_min_improvement_pct,
            cheap_gate_max_correctness_stage=cheap_gate_max_correctness_stage,
            snr_threshold=snr_threshold,
            max_iterations=max_iters,
            max_time_hours=max(0.05, max_hours),
            time_per_iteration_sec=per_iter,
            git_branch=git_branch,
            workspace_dir=workspace_dir,
            backend=backend,
            fellow=fellow,
            noise_floor_pct=noise_floor_pct,
            keep_reverify_repeats=keep_reverify_repeats,
            keep_reverify_required=require_keep_reverify,
            small_change_escalate_after=small_change_escalate_after,
            small_change_max_diff_lines=small_change_max_diff_lines,
            require_structural_rewrite=require_structural_rewrite,
            pmc_execution_mode=pmc_execution_mode,
            pmc_counter_set=pmc_counter_set,
        )
        tracker = ExperimentTracker(config.experiments_dir)
        loop_runner = IterationLoop(iter_config, tracker, config)

        os.environ.setdefault(
            "CLAUDE_CODE_PROMPT_CACHE_TTL", "1h" if max_iters > 1 else "5m"
        )

        program_parts = []
        if task_card_file:
            task_card_md = Path(task_card_file).read_text(errors="replace")
            errors = validate_first_principles_task_card(task_card_md)
            if errors:
                raise click.ClickException(
                    "invalid first-principles task card: " + "; ".join(errors)
                )
            program_parts.append(task_card_md)
        elif require_task_card:
            raise click.ClickException(
                "first-principles task card required; pass --task-card-file "
                "or --allow-missing-task-card"
            )
        if program_md_file and Path(program_md_file).exists():
            program_parts.append(Path(program_md_file).read_text(errors="replace"))
        program_md = "\n\n".join(part.strip() for part in program_parts if part.strip())
        from kernel_agents.orchestrator.precedents import research_precedents
        from kernel_agents.tracker import UsageAccumulator

        usage = UsageAccumulator()
        pre_task_context = asyncio.run(research_precedents(
            config,
            program_md=program_md,
            workspace=workspace_dir,
            kernel_path=kernel,
            usage=usage,
        ))
        agent_fn = make_agent_fn(
            config=config,
            program_md=program_md,
            fellow_name=fellow,
            pre_task_context=pre_task_context,
            usage=usage,
        )

        if config.provider == "claude":
            # Root containers: claude CLI bypassPermissions needs IS_SANDBOX=1.
            if hasattr(os, "geteuid") and os.geteuid() == 0:
                os.environ.setdefault("IS_SANDBOX", "1")
            # SDK streaming transport needs /api/v1/llm-proxy, not /llm-gateway.
            _base = os.environ.get("ANTHROPIC_BASE_URL", "")
            if _base.rstrip("/").endswith("/llm-gateway"):
                os.environ["ANTHROPIC_BASE_URL"] = (
                    _base.rstrip("/").rsplit("/llm-gateway", 1)[0] + "/api/v1/llm-proxy")

        asyncio.run(loop_runner.run(agent_fn=agent_fn, usage=usage))
    except Exception as exc:  # noqa: BLE001 - always emit a terminal result first
        run_error = exc
        restore_performed, restore_reason = _revert_new_commits(start_head)
        click.echo(f"[forge-loop] ERROR: {type(exc).__name__}: {exc}", err=True)
        click.echo(f"[forge-loop] restore: {restore_reason}", err=True)
    finally:
        baseline_ms = (
            getattr(getattr(loop_runner, "ic", None), "baseline_wall_ms", None)
            if loop_runner is not None else None
        )
        best_ms = getattr(loop_runner, "best_wall_ms", None) if loop_runner is not None else None
        experiment = getattr(loop_runner, "experiment", None) if loop_runner is not None else None
        result = {
            "baseline_ms": baseline_ms,
            "best_ms": best_ms,
            "improved": bool(baseline_ms and best_ms and best_ms < baseline_ms),
            "experiment_id": getattr(experiment, "experiment_id", None),
            "status": "error" if run_error else "ok",
            "termination_reason": getattr(loop_runner, "termination_reason", None)
            if loop_runner is not None else None,
        }
        if run_error is not None:
            result.update({
                "error_type": type(run_error).__name__,
                "error": str(run_error),
                "head_before": start_head,
                "head_after": None,
                "head_restored": restore_performed,
                "restore_reason": restore_reason,
            })
            try:
                result["head_after"] = _git_stdout("rev-parse", "HEAD")
            except (OSError, subprocess.SubprocessError):
                result["head_after"] = None
        payload = json.dumps(result)
        if result_json:
            Path(result_json).write_text(payload)
        # Sentinel-wrapped so the caller can extract it from mixed loop stdout.
        click.echo(f"__FORGE_RESULT__{payload}__FORGE_RESULT__")
    if run_error is not None:
        raise click.ClickException(
            f"forge-loop failed: {type(run_error).__name__}: {run_error}"
        ) from run_error


@main.command("program")
@click.argument("task_file", type=click.Path(exists=True))
def program(task_file):
    """Generate a program.md instruction document from a task definition.

    This document guides the agent during autonomous iteration loops.

    Example:
        kernel-agents program tasks/sla_bwd_attention.yaml > program.md
    """
    from kernel_agents.loop.program import generate_program_md

    task_yaml = Path(task_file).read_text()
    config = Config.from_env()
    click.echo(generate_program_md(task_yaml, config.knowledge_dir))


@main.command("memo")
@click.argument("task_file", type=click.Path(exists=True))
def memo(task_file):
    """Preview the strategy memo the orchestrator will see for a task.

    Reads experiments/*.json and surfaces past campaigns matching the
    task's operation, plus the best wall_ms achieved per backend, so
    you can sanity-check what the architect will be told before
    starting a campaign.

    Example:
        kernel-agents memo tasks/sla_bwd_attention.yaml
    """
    import yaml as _yaml

    from kernel_agents.learning.architect_memo import build_strategy_memo

    config = Config.from_env()
    task = _yaml.safe_load(Path(task_file).read_text()) or {}
    memo_text = build_strategy_memo(
        operation=task.get("operation", ""),
        shape=task.get("shapes", {}).get("primary"),
        backends=task.get("backends"),
        experiments_dir=Path(config.experiments_dir),
    )
    if memo_text:
        click.echo(memo_text)
    else:
        click.echo("(no prior campaign data for this operation)")


# ─── Learning commands ───

@main.command("report")
@click.argument("experiment_id")
@click.option("--output", "-o", default=None, help="Write report to file")
def report(experiment_id, output):
    """Generate a final optimization report for an experiment.

    Example:
        kernel-agents report <experiment-id>
        kernel-agents report <experiment-id> -o report.md
    """
    from kernel_agents.report.generator import ReportGenerator

    config = Config.from_env()
    from kernel_agents.tracker import ExperimentTracker
    tracker = ExperimentTracker(config.experiments_dir)
    exp = tracker.get(experiment_id)
    report_md = ReportGenerator().generate(experiment=exp)

    if output:
        Path(output).write_text(report_md)
        click.echo(f"Report written to {output}")
    else:
        click.echo(report_md)


@main.command()
@click.option("--workspace", required=True, help="Workspace directory")
@click.option("--watch", is_flag=True, help="Auto-refresh every 10 seconds")
@click.option("--interval", default=10, help="Refresh interval in seconds (with --watch)")
def monitor(workspace, watch, interval):
    """Real-time dashboard of kernel-agents operations.

    Shows latest results, agent coordination, and tuning DB stats.

    Examples:
        kernel-agents monitor --workspace /path/to/workspace
        kernel-agents monitor --workspace /path/to/workspace --watch
        kernel-agents monitor --workspace /path/to/workspace --watch --interval 5
    """
    from kernel_agents.monitor.dashboard import Dashboard

    config = Config.from_env()
    dash = Dashboard(
        workspace=workspace,
        kernel_agents_dir=config.project_root,
    )

    if watch:
        try:
            while True:
                # Clear screen
                click.echo("\033[2J\033[H", nl=False)
                click.echo(dash.render())
                import time as _time
                _time.sleep(interval)
        except KeyboardInterrupt:
            click.echo("\nMonitor stopped.")
    else:
        click.echo(dash.render())


@main.command("tail")
@click.option("--workspace", required=True, help="Workspace directory")
@click.option("--interval", default=0.5, type=float, help="Poll interval seconds")
@click.option("--from-start", is_flag=True, help="Replay existing log content, not just new lines")
def tail(workspace, interval, from_start):
    """Stream agent events to stdout (for Claude Code Monitor / piping).

    One line per event: "[KA HH:MM:SS][<agent>] <message>". Designed so a parent
    process (Claude Code's Monitor tool, `grep --line-buffered`, etc.) sees every
    fellow state transition and iteration in real time.

    Examples:
        kernel-agents tail --workspace /path/to/workspace
        kernel-agents tail --workspace ... | grep --line-buffered -E "ERROR|DONE"
    """
    import time as _time
    ws = Path(workspace)
    log_dir = ws / "agent_logs"

    # Track byte offset per log file so we only emit new lines.
    offsets: dict[str, int] = {}

    def _scan_logs() -> None:
        if not log_dir.exists():
            return
        for p in sorted(log_dir.glob("*.log")):
            name = p.stem
            start = offsets.get(str(p))
            if start is None:
                # First time seeing this file: skip existing content unless --from-start.
                start = 0 if from_start else p.stat().st_size
            try:
                with open(p, "r") as f:
                    f.seek(start)
                    data = f.read()
                    offsets[str(p)] = f.tell()
            except OSError:
                continue
            for line in data.splitlines():
                if line.strip():
                    click.echo(f"[{name}] {line}", nl=True)
        sys.stdout.flush()

    click.echo(f"[KA tail] watching {ws} (interval={interval}s)")
    try:
        while True:
            _scan_logs()
            _time.sleep(interval)
    except KeyboardInterrupt:
        click.echo("\n[KA tail] stopped")


@main.command("decisions")
@click.argument("workspace", type=click.Path(file_okay=False))
@click.option("--follow", is_flag=True, help="Wait for new decisions")
@click.option("--include-content", is_flag=True,
              help="Print captured prompts/responses (capture must be explicitly enabled)")
@click.option("--kind", default="", help="Only show one event kind")
@click.option("--interval", default=0.5, type=click.FloatRange(min=0.05))
def decisions(workspace, follow, include_content, kind, interval):
    """Explain campaign and optimization decisions from WORKSPACE."""
    import time as _time

    from kernel_agents.monitor.decision_timeline import DecisionTimeline

    timeline = DecisionTimeline(workspace)
    if not timeline.path.exists() and not follow:
        raise click.UsageError(f"no decision timeline at {timeline.path}")
    offset = 0
    try:
        while True:
            events, offset = timeline.read(offset)
            for event in events:
                if kind and event.get("kind") != kind:
                    continue
                where = "/".join(
                    value for value in (event.get("stage"), event.get("actor")) if value
                )
                click.echo(
                    f"[{event.get('timestamp', '?')}][{where or 'kernel-forge'}] "
                    f"{event.get('decision', '?')} — {event.get('reason') or '(no reason)'}"
                )
                evidence = event.get("evidence") or {}
                if evidence:
                    click.echo("  evidence: " + json.dumps(evidence, ensure_ascii=False))
                if include_content:
                    for label, body in timeline.load_content(event).items():
                        click.echo(f"\n--- {label} ---\n{body.rstrip()}\n")
            if not follow:
                break
            _time.sleep(interval)
    except KeyboardInterrupt:
        click.echo("\nDecision timeline stopped")


@main.command("sweep")
@click.option("--driver", required=True, help="Bench driver; reads the config from --config-env-var")
@click.option("--shape", required=True, help="GEMM shape as M,N,K (e.g. 32,2112,7168)")
@click.option("--config-env-var", default="KF_CONFIG",
              help="Env var the driver reads for the candidate config (default: KF_CONFIG)")
@click.option("--gpus", default=None, help="Comma GPU ids to fan out over (default: all visible)")
@click.option("--split-k", default="1,2,3,4,5,6,8", help="SPLIT_K values to sweep")
@click.option("--reduce-block", default="32,64,128", help="REDUCE_BLOCK values to sweep")
@click.option("--block-n", default="16,32,64", help="BLOCK_N (N-tile) values to sweep")
@click.option("--min-occ", default=0.5, type=float,
              help="Prune candidates below this fraction of CU occupancy before benching")
@click.option("--driver-arg", "driver_args", multiple=True, help="Extra driver arg (repeatable)")
def sweep(driver, shape, config_env_var, gpus, split_k, reduce_block, block_n, min_occ, driver_args):
    """Joint config sweep, fanned out across the idle GPUs.

    Sweeps the COUPLED axes (SPLIT_K x REDUCE_BLOCK x BLOCK_N) together — a one-variable-at-a-
    time search misses the joint optimum — prunes launch-starved configs with the occupancy
    model (no bench wasted), benches the rest concurrently (one per GPU), and reports the
    fastest correct config.

    Example:
        kernel-agents sweep --driver tests/driver.py --shape 32,2112,7168 \\
            --config-env-var KF_CONFIG --gpus 0,1,2,3,4,5,6,7
    """
    import os
    import re
    import subprocess

    from kernel_agents.mcp_server.tools.sweep import plan_and_run_sweep
    from kernel_agents.pipeline.hardware import capture_rocminfo, resolve_cu_count
    from kernel_agents.pipeline.sweep import SweepSpec

    def ints(s):
        return [int(x) for x in s.split(",") if x.strip()]

    M, N, _K = (int(x) for x in shape.split(","))
    spec = SweepSpec(axes={"SPLIT_K": ints(split_k),
                           "REDUCE_BLOCK": ints(reduce_block), "BLOCK_N": ints(block_n)})

    if gpus:
        gpu_ids = ints(gpus)
    else:
        try:
            vis = subprocess.run(
                ["rocm-smi", "--showid"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            gpu_ids = sorted({int(m) for m in re.findall(r"GPU\[(\d+)\]", vis.stdout)}) or [0]
        except (OSError, subprocess.SubprocessError):
            gpu_ids = [0]

    cu = resolve_cu_count(os.getenv("GPU_TARGET"), rocminfo_text=capture_rocminfo())
    out = asyncio.run(plan_and_run_sweep(
        driver, spec, M=M, N=N, cu_count=cu, gpus=gpu_ids, config_env_var=config_env_var,
        driver_args=["--shape", shape, *driver_args], min_occ=min_occ))

    click.echo(f"Sweep: {len(out['candidates'])} candidates -> {len(out['pruned'])} pruned "
               f"(occupancy < {min_occ:.0%} of {cu} CUs), {len(out['kept'])} benched across "
               f"{len(gpu_ids)} GPU(s).")
    ok = sorted((r for r in out["results"] if r.get("wall_ms") and r.get("correct")),
                key=lambda r: r["wall_ms"])
    for r in ok[:10]:
        click.echo(f"  {r['wall_ms']*1000:8.2f} us  gpu{r['gpu']}  {r['config']}")
    best = out["best"]
    click.echo(f"\nBEST: {best['wall_ms']*1000:.2f} us  {best['config']}" if best
               else "\nNo correct, benchable candidate found.")


if __name__ == "__main__":
    main()
