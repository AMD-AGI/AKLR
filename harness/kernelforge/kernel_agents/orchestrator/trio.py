# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Trio mode — a Builder agent plus two Critics collaborate on each loop iteration.

Drop-in replacement for the single-shot `make_agent_fn` agent. Every iteration
runs two phases, and the Builder must produce a CONCRETE PLAN before it is
allowed to touch code (the Edit/Write tools are withheld during planning):

  Phase 1 — PLAN
    - Builder       : writes a concrete plan (exact file:line target, the change,
                      expected impact, validation) — no edits yet.
    - Design Critic : reviews the *plan* — bottleneck classification, structural
                      feasibility, opportunity cost, risk. Cheap to revise here.

  Phase 2 — IMPLEMENT
    - Builder       : implements the approved plan — makes exactly ONE edit.
    - Impl Critic   : reviews the *actual diff* — correctness bugs, perf pitfalls,
                      register/LDS pressure — and debugs.

If a Critic returns `VERDICT: REVISE`, the Builder revises within that phase
(up to `max_revision_rounds` times) before moving on.

The returned rationale feeds the IterationLoop exactly like `make_agent_fn`'s:
the loop still commits / validates / benches / keeps-or-reverts. Trio mode just
raises the quality of the edit *before* the loop spends a bench cycle on it.
"""

from __future__ import annotations

import asyncio
import functools
import os
import sys
from pathlib import Path

# Flush every print — the IterationLoop redirects stdout to a file (block
# buffered), so without this the trio's progress lines (`[trio:profile]`,
# `[trio:plan]`, ...) only appear when the process exits, not live.
print = functools.partial(print, flush=True)
from collections.abc import Awaitable, Callable

from kernel_agents.config import Config
from kernel_agents.orchestrator.prompt_budget import (
    apply_lean_prompt_budget,
    fellow_reference_policy,
    lean_policy_section,
    limit_text,
    production_quality_section,
    tool_discipline_section,
)
from kernel_agents.tracker.usage import UsageAccumulator


def _verdict(text: str) -> str:
    """Extract APPROVE / REVISE from a critic response. Ambiguous -> APPROVE.

    The loop's validate+bench is the hard gate; an ambiguous critic shouldn't
    burn an extra revision round, so only an explicit REVISE triggers one.
    """
    return "REVISE" if "VERDICT: REVISE" in text.upper() else "APPROVE"


def _first_line(text: str, prefix: str = "") -> str:
    """First non-empty line.

    With `prefix`: return the first line starting with it (prefix stripped), or
    "" if none — so callers can chain fallbacks with `or`. Markdown markup is
    tolerated: `**PROFILE:** x`, `### PROFILE: x`, `- PROFILE: x` all match a
    `"PROFILE:"` prefix. Without `prefix`: return the first non-empty line.
    """
    lines = [l for l in (text or "").splitlines() if l.strip()]
    if not lines:
        return ""
    if prefix:
        pu = prefix.upper()
        for l in lines:
            # tolerate markdown: drop bold/italic stars, leading heading/bullet markup
            norm = l.replace("*", "").lstrip("#->| \t")
            if norm.upper().startswith(pu):
                return norm[len(prefix):].strip()
        return ""
    return lines[0].strip()


def _loop_profiler_evidence(experiment_history: str) -> str:
    prefix = "[PROFILER EVIDENCE] "
    for line in experiment_history.splitlines():
        if line.startswith(prefix):
            return line[len(prefix):].strip()
    return ""


def _field(text: str, name: str) -> str:
    """Value of a labelled field — tolerant of markdown markup AND of the value
    sitting on the line *after* the label (`PROFILE:` then content below).

    `name` is given with no trailing colon. Returns "" if not found.
    """
    lines = (text or "").splitlines()
    nu = name.upper()
    for i, l in enumerate(lines):
        norm = l.replace("*", "").lstrip("#->| \t").rstrip()
        if norm.upper().split(":", 1)[0].strip() != nu:
            continue
        if ":" in norm:
            val = norm.split(":", 1)[1].strip()
            if val:
                return val
        # header-only line — value is on the next non-empty line
        for j in range(i + 1, min(i + 4, len(lines))):
            if lines[j].strip():
                return lines[j].replace("*", "").lstrip("#->| \t").strip()
        return ""
    return ""


def _bash_rtk_stats(calls: list) -> tuple[int, int, list[str]]:
    """RTK-prefix compliance for the Bash tool calls an agent made.

    `calls` is the (name, input_dict) list captured from a query. Returns
    (rtk_prefixed, total_bash_calls, up-to-3 non-compliant command samples).
    A command "uses rtk" if it starts with `rtk ` — chains that only rtk some
    segments are conservatively counted as non-compliant (honest under-count).
    """
    bash = [str(ti.get("command", "")).strip() for tn, ti in calls if tn == "Bash"]
    compliant = [c for c in bash if c.startswith("rtk ") or c == "rtk"]
    non = [c for c in bash if c not in compliant]
    return len(compliant), len(bash), non[:3]


# The trio's three roles ARE the project's real agents. Each of the four blocks
# below is *appended* to a real agent's standing system prompt (role + knowledge
# base + skills) — it adds only the trio-workflow for that phase, it does NOT
# re-teach GPU-kernel expertise (the agent already has that).

_TRIO_PLAN_BLOCK = """

---

# TRIO MODE — you are the BUILDER, PLAN phase

Everything above is your standing role and knowledge base. This section is the
trio workflow: you are the Builder in a three-agent trio (Builder + Design
Critic + Impl Critic) inside an autonomous iteration loop.

PLAN phase — the Edit and Write tools are withheld. Investigate and plan only.

1. PROFILE — rocprofv3 PMC data for the current kernel is in the user message.
   Classify the bottleneck FROM that measured data (wait/MFMA <5 compute-bound,
   >10 memory-bound; VMEM, VGPR, LDS). Do not override the numbers with intuition.
2. CONSULT THE KNOWLEDGE BASE — use the `Read` tool on the knowledge-base files
   relevant to this kernel and bottleneck (the index is in your system prompt
   above and in the task program below). You MUST Read at least one — an
   ungrounded plan is rejected by a deterministic gate before the critic sees it.
3. PLAN — write ONE concrete change grounded in steps 1 and 2.

## Required output format
  PROFILE: <what the PMC shows + the bottleneck class you read from it>
  KB_BASIS: <which KB file(s) you Read + the specific guidance you apply>
  BOTTLENECK: <compute|memory|LDS|register|scheduling> — must follow from PROFILE
  CHANGE: <the single change, naming the exact construct/region>
  LOCATION: <file:line the edit will touch>
  EXPECTED: <impact + mechanism, tied to PROFILE + KB_BASIS>
  RISKS: <occupancy / numerical / layout cliffs>
  TEST: <how to validate / what result proves a regression>

## Task program
{program_md}
{prior_knowledge}
"""

_TRIO_IMPL_BLOCK = """

---

# TRIO MODE — you are the BUILDER, IMPLEMENT phase

Everything above is your standing role and knowledge base. This section is the
trio workflow for the IMPLEMENT phase: you now have the Edit/Write tools.

Implement the APPROVED plan exactly — exactly ONE logical change, the one in the
plan. Do not expand scope. Do NOT git commit (the loop does that). If you get
Implementation Critic feedback, fix the edit to address it (BLOCKER items are
mandatory) or justify briefly why a concern does not apply.

## Required output format
  IMPLEMENTED: <one sentence — what you edited, file:line>
  DEVIATIONS: <none, or what you changed vs the plan and why>
  TEST: <one sentence — how to validate / what proves regression>

## Task program
{program_md}
{prior_knowledge}
"""

_TRIO_DESIGN_CRITIC_BLOCK = """

---

# TRIO MODE — you are the DESIGN CRITIC

Everything above is your standing architect role. In the trio you apply exactly
that judgement to review the BUILDER's *plan* — before any code is written (the
same pre-iteration design review you always do), ending with a binary verdict.

## Check
- Grounded in PROFILE: does the plan's BOTTLENECK actually follow from the
  rocprofv3 PMC data, or did the Builder override the measured numbers?
- Grounded in the KB: is KB_BASIS real — specific cited guidance, not hand-wavy?
- Structural feasibility, concreteness, opportunity cost, honest RISKS.
You do NOT review line-level code (none exists yet) and you do NOT edit.

## Output — END your response with exactly one of these lines:
  VERDICT: APPROVE
  VERDICT: REVISE
Then 1-4 bullets: [BLOCKER|WARNING|INFO] <concern> -> <what to change>. <150 words.

## Task program
{program_md}
{prior_knowledge}
"""

_TRIO_IMPL_CRITIC_BLOCK = """

---

# TRIO MODE — you are the IMPLEMENTATION CRITIC

Everything above is your standing reviewer role and checklist. In the trio you
apply exactly that checklist to the BUILDER's *actual diff* against the approved
plan.

Review the actual uncommitted diff supplied in the user message. Check it
implements the approved plan (flag scope creep / silent deviations), is correct,
and trips none of the production pitfalls in your checklist. You do NOT edit.
The Builder is not allowed to build, test, benchmark, or profile in
this phase. Therefore, do not return REVISE solely because compiled resources,
lowered ISA, runtime correctness, or timing evidence is not present yet. Mark
such evidence as a required post-trio validation gate; the outer KernelForge
loop owns those dynamic checks. Return REVISE only for a blocker visible in the
source/diff or a mismatch with the approved plan.

## Output — END your response with exactly one of these lines (this overrides
the APPROVE / REQUEST_CHANGES wording in your standing role):
  VERDICT: APPROVE
  VERDICT: REVISE
Then 1-5 bullets: [BLOCKER|WARNING|INFO] file:line — <issue> -> <fix>. <180 words.

## Task program
{program_md}
{prior_knowledge}
"""


def make_trio_agent_fn(
    config: Config,
    program_md: str,
    fellow_name: str = "triton-fellow",
    pre_task_context: str = "",
    driver_script: str | None = None,
    primary_shape: dict | None = None,
    max_revision_rounds: int = 1,
    usage: UsageAccumulator | None = None,
) -> Callable[[str, str], Awaitable[str]]:
    """Create a trio `agent_fn` for the autonomous IterationLoop.

    Same call signature as `kernel_agents.orchestrator.agent.make_agent_fn`:
        async fn(kernel_path: str, experiment_history: str) -> rationale

    Args:
        config: Runtime configuration.
        program_md: The task program document (shared by all three roles).
        fellow_name: Label for logging only.
        pre_task_context: Prior knowledge injected into each role at a bounded size.
        driver_script: Test/bench driver path. If it supports `--profile`, the
            trio runs a rocprofv3 PMC pass before each PLAN phase and feeds the
            result to the Builder so the plan is grounded in measured data.
        primary_shape: Primary shape dict for the profiling pass.
        max_revision_rounds: How many times the Builder may revise after Critic
            feedback, *per phase* (plan and implement each get this budget).
    """
    if config.provider == "codex":
        from kernel_agents.orchestrator.codex import make_codex_trio_agent_fn

        return make_codex_trio_agent_fn(
            config=config,
            program_md=program_md,
            fellow_name=fellow_name,
            pre_task_context=pre_task_context,
            driver_script=driver_script,
            primary_shape=primary_shape,
            max_revision_rounds=max_revision_rounds,
            usage=usage,
        )

    program_md, pre_task_context, _ = apply_lean_prompt_budget(
        config,
        program_md=program_md,
        pre_task_context=pre_task_context,
    )

    try:
        from claude_agent_sdk import ClaudeAgentOptions, query
    except ImportError:
        print(
            "Error: claude-agent-sdk is not installed.\n"
            "Install it with: pip install claude-agent-sdk",
            file=sys.stderr,
        )
        raise SystemExit(1)

    shape_arg = ",".join(f"{k}={v}" for k, v in (primary_shape or {}).items())

    async def _profile() -> str:
        """Run the driver's `--profile` mode for a PMC bottleneck readout.

        Returns a compact rocprofv3 summary, or a short note if profiling is
        unavailable (no driver, driver lacks --profile, or it errored).
        """
        if not driver_script:
            return "(no driver supplied — profiling skipped; classify the bottleneck from a static read of the kernel and state that it is unverified)"
        cmd = [sys.executable, driver_script, "--profile"]
        if shape_arg:
            cmd += ["--shape", shape_arg]
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=480)
        except (asyncio.TimeoutError, OSError) as e:
            return f"(profiling failed: {e} — classify the bottleneck from a static read and mark it unverified)"
        out = stdout.decode(errors="replace").strip()
        if proc.returncode != 0 or not out or "PMC" not in out:
            tail = stderr.decode(errors="replace").strip()[-300:]
            return f"(profiling produced no PMC data — classify from a static read and mark it unverified; driver stderr tail: {tail})"
        return out

    prior = (
        f"{chr(10)}## Prior Knowledge{chr(10)}{pre_task_context}"
        if pre_task_context else ""
    )
    critic_program = program_md
    critic_context = pre_task_context
    if config.lean_mode:
        critic_program = limit_text(
            program_md,
            label="critic task contract",
            max_chars=min(config.lean_max_program_chars, 3000),
        )
        critic_context = limit_text(
            pre_task_context,
            label="critic design evidence",
            max_chars=min(config.lean_max_context_chars, 1600),
        )
    critic_prior = (
        f"{chr(10)}## Prior Knowledge{chr(10)}{critic_context}"
        if critic_context else ""
    )

    # Full mode preserves the real fellow prompts. Lean mode avoids constructing
    # every fellow's KB/skill prompt only to discard it; each role instead gets
    # its phase contract and reads the relevant knowledge on demand.
    from kernel_agents.fellows.base import FELLOW_TOOLS

    _builder_name = fellow_name
    builder_source_tools = FELLOW_TOOLS
    design_source_tools = FELLOW_TOOLS
    reviewer_source_tools = FELLOW_TOOLS
    builder_role = ""
    architect_role = ""
    reviewer_role = ""
    if config.lean_mode:
        builder_role = fellow_reference_policy(config, _builder_name, "on-demand")
        architect_role = "You are KernelForge's GPU-kernel design critic.\n"
        reviewer_role = "You are KernelForge's GPU-kernel implementation critic.\n"
    else:
        from kernel_agents.fellows.base import build_fellow_definitions

        definitions = build_fellow_definitions(config)
        _builder_name = fellow_name if fellow_name in definitions else "triton-fellow"
        fellow = definitions.get(_builder_name) or next(iter(definitions.values()))
        architect = definitions["architect"]
        reviewer = definitions["reviewer"]
        builder_role = fellow.prompt
        architect_role = architect.prompt
        reviewer_role = reviewer.prompt
        builder_source_tools = fellow.tools
        design_source_tools = architect.tools
        reviewer_source_tools = reviewer.tools
    print(f"  [trio] roles -> Builder={_builder_name}, Design Critic=architect, "
          f"Impl Critic=reviewer")

    quality = production_quality_section()
    if config.lean_mode:
        runtime_policy = lean_policy_section(config) + """\

## Tool usage
There is no shell in this trio turn. Use only the role-specific read or edit
tools provided; KernelForge owns profiling, diff capture, and validation.
"""
    else:
        runtime_policy = tool_discipline_section(config)
    builder_plan_system = (
        builder_role
        + _TRIO_PLAN_BLOCK.format(program_md=program_md, prior_knowledge=prior)
        + quality
        + runtime_policy
    )
    builder_impl_system = (
        builder_role
        + _TRIO_IMPL_BLOCK.format(program_md=program_md, prior_knowledge=prior)
        + quality
        + runtime_policy
    )
    design_system = (
        architect_role
        + _TRIO_DESIGN_CRITIC_BLOCK.format(
            program_md=critic_program,
            prior_knowledge=critic_prior,
        )
        + quality
        + runtime_policy
    )
    impl_system = (
        reviewer_role
        + _TRIO_IMPL_CRITIC_BLOCK.format(
            program_md=critic_program,
            prior_knowledge=critic_prior,
        )
        + quality
        + runtime_policy
    )

    # Tool lists come from the real agents — minus mcp__ tools (no MCP server in
    # the loop path). PLAN also drops Edit/Write: the Builder cannot touch code
    # until it has an approved plan.
    def _no_mcp(tools: list[str] | None) -> list[str]:
        filtered = [t for t in (tools or []) if not t.startswith("mcp__")]
        if config.lean_mode:
            allowed = {"Read", "Edit", "Write", "Grep", "Glob"}
            filtered = [tool for tool in filtered if tool in allowed]
        return filtered
    plan_tools = [
        tool for tool in _no_mcp(builder_source_tools) if tool not in ("Edit", "Write")
    ]
    impl_tools = _no_mcp(builder_source_tools)
    design_tools = _no_mcp(design_source_tools)
    impl_critic_tools = _no_mcp(reviewer_source_tools)

    def _opts(system_prompt: str, tools: list[str], cwd: str) -> ClaudeAgentOptions:
        option_fields = getattr(ClaudeAgentOptions, "__dataclass_fields__", None)
        extras = {}
        if config.lean_mode and (option_fields is None or "effort" in option_fields):
            extras["effort"] = config.lean_effort
        else:
            extras["thinking"] = {
                "type": "enabled",
                "budget_tokens": config.lean_thinking_budget if config.lean_mode else 3000,
            }
        if (
            config.lean_mode
            and config.lean_isolate_settings
            and (option_fields is None or "setting_sources" in option_fields)
        ):
            extras["setting_sources"] = []
        return ClaudeAgentOptions(
            model=config.model,
            cwd=cwd,
            allowed_tools=tools,
            max_turns=min(
                config.max_turns,
                config.lean_max_turns if config.lean_mode else 30,
            ),
            permission_mode="acceptEdits" if config.lean_mode else "bypassPermissions",
            system_prompt=system_prompt,
            **extras,
            # --bare skips hooks/LSP/plugin-sync that hang in headless containers.
            # The SDK expects extra_args as flag -> value (None for valueless flags).
            # OFF by default: on Claude CLI >=2.1.x `--bare` makes the query return
            # is_error=True (every call fails); re-enable with FORGE_BARE=1.
            extra_args=({"bare": None} if os.environ.get("FORGE_BARE") == "1" else {}),
        )

    def _bounded(text: str, label: str, max_chars: int | None = None) -> str:
        if not config.lean_mode:
            return text
        return limit_text(
            text,
            label=label,
            max_chars=max_chars or config.lean_max_context_chars,
        )

    async def _kernel_diff(kernel_path: str, cwd: str) -> str:
        """Collect the review diff outside the model and keep it prompt-safe."""
        try:
            process = await asyncio.create_subprocess_exec(
                "git",
                "-C",
                cwd,
                "diff",
                "--no-ext-diff",
                "--unified=3",
                "--",
                Path(kernel_path).name,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=15)
        except (asyncio.TimeoutError, OSError) as exc:
            return f"(host diff unavailable: {exc})"
        if process.returncode:
            detail = stderr.decode(errors="replace").strip()[-300:]
            return f"(host diff failed: {detail or f'exit {process.returncode}'})"
        rendered = stdout.decode(errors="replace").strip()
        return _bounded(rendered or "(no uncommitted kernel diff)", "kernel diff")

    async def _run(system_prompt: str, tools: list[str], cwd: str, prompt: str,
                   tool_sink: list | None = None, label: str = "") -> str:
        """Run one agent query, retrying once on a transient SDK failure.

        If `tool_sink` is given, every tool call the agent makes is appended as
        (name, input_dict) — used to verify the Builder actually Read
        knowledge-base files while planning. Tool calls are only published to
        `tool_sink` on a successful attempt, never from a failed partial run.

        On success, logs RTK-prefix compliance for any Bash calls the agent
        made — so token-saving discipline is auditable in the trace, not assumed.
        """
        last_err: Exception | None = None
        for attempt in (1, 2):
            text = ""
            calls: list = []
            try:
                async for message in query(prompt=prompt, options=_opts(system_prompt, tools, cwd)):
                    if usage is not None:
                        usage.add_from_message(message)
                    if hasattr(message, "content"):
                        for block in message.content:
                            if hasattr(block, "text"):
                                text += block.text
                            elif block.__class__.__name__ == "ToolUseBlock":
                                calls.append((getattr(block, "name", "?"),
                                              getattr(block, "input", {}) or {}))
                if tool_sink is not None:
                    tool_sink.extend(calls)
                rtk_ok, bash_total, rtk_non = _bash_rtk_stats(calls)
                if bash_total:
                    line = f"  [trio:rtk] {label or 'agent'}: {rtk_ok}/{bash_total} Bash calls rtk-prefixed"
                    if rtk_non:
                        line += " | not: " + "; ".join(c[:48] for c in rtk_non)
                    print(line)
                return _bounded(text.strip(), f"{label or 'trio'} output")
            except Exception as e:  # noqa: BLE001 - SDK retry boundary
                last_err = e
                if attempt == 1:
                    print(f"  [trio] agent query failed ({e}); retrying once in 5s...")
                    await asyncio.sleep(5)
        raise RuntimeError(f"trio agent query failed twice: {last_err}")

    async def agent_fn(kernel_path: str, experiment_history: str) -> str:
        cwd = str(Path(kernel_path).parent)
        _, _, history = apply_lean_prompt_budget(
            config,
            program_md="",
            pre_task_context="",
            experiment_history=experiment_history,
        )
        history = history or "(none — this is iteration 1)"

        # ─── Phase 0: PROFILE — measured PMC data to ground the plan ───
        profile_data = _loop_profiler_evidence(experiment_history)
        if profile_data:
            print("  [trio:profile] using loop-owned rocprofv3 evidence...")
        else:
            print("  [trio:profile] running driver PMC pass...")
            profile_data = await _profile()
        profile_data = _bounded(profile_data, "profiler evidence", 3000)
        print(f"  [trio:profile] {_first_line(profile_data)}"[:170])

        # ─── Phase 1: PLAN — Builder profiles + consults KB + plans ───
        # A plan must be grounded: the Builder must Read knowledge-base files AND
        # state explicit PROFILE: and KB_BASIS: lines. That is gated
        # deterministically in code (the grounding gate below); the LLM Design
        # Critic then reviews *substance* — never has to police format.

        async def _builder_plan(prompt: str) -> tuple[str, list[str]]:
            """Run the Builder PLAN agent; return (plan_text, kb_files_read)."""
            calls: list = []
            text = await _run(builder_plan_system, plan_tools, cwd, prompt,
                               tool_sink=calls, label="builder/plan")
            kb = [
                str(ti.get("file_path", ""))
                for tn, ti in calls
                if tn == "Read" and "knowledge_base" in str(ti.get("file_path", ""))
            ]
            kb_label = ", ".join(Path(p).name for p in kb) if kb else "(NONE)"
            print(f"  [trio:plan] KB files Read: {kb_label}")
            print(f"  [trio:plan] PROFILE:   {_field(text, 'PROFILE') or '(folded into BOTTLENECK)'}"[:200])
            print(f"  [trio:plan] KB_BASIS:  {_field(text, 'KB_BASIS') or '(folded into plan prose)'}"[:200])
            print(f"  [trio:plan] BOTTLENECK:{_field(text, 'BOTTLENECK') or '(not stated)'}"[:160])
            print(f"  [trio:plan] CHANGE:    {_field(text, 'CHANGE') or _first_line(text)}"[:160])
            return text, kb

        def _plan_gaps(text: str, kb: list[str]) -> list[str]:
            """Deterministic grounding gate — the verifiable, unambiguous check.

            Only hard-gates on "did the Builder actually Read knowledge-base
            files" (captured from tool calls — cannot be faked).
            Whether the *prose* is well-grounded is a substance judgement left
            to the LLM Design Critic; string-matching exact `PROFILE:` line
            prefixes just fights the model over formatting.
            """
            return [] if kb else ["Builder Read no knowledge_base file — plan is not KB-grounded"]

        def _grounding_revise_prompt(prev_plan: str, gaps: list[str]) -> str:
            return f"""\
## Target kernel
{kernel_path}

## Profiling data (rocprofv3 PMC — measured this iteration)
{profile_data}

## Your previous plan
{prev_plan}

## GROUNDING GATE — VERDICT: REVISE (mandatory)
Your plan is not grounded: {'; '.join(gaps)}.
A revision is still a plan — it MUST be KB-grounded. Use the `Read` tool NOW on
the knowledge-base files relevant to this kernel and its bottleneck (paths are
in your Program context), then write the plan applying what you read. ONE
logical change, no edits.
"""

        async def _grounded_plan(prompt: str, max_ground_fixes: int = 2) -> tuple[str, list[str]]:
            """Plan, then re-plan until the Builder has actually Read a KB file.

            The grounding gate gets its OWN budget, separate from the Design
            Critic's substance-review budget — so an ungrounded plan (including
            one produced by a substance revision that forgot to re-read the KB)
            always gets re-grounded before it reaches the critic or IMPLEMENT.
            """
            text, kb = await _builder_plan(prompt)
            for _ in range(max_ground_fixes):
                gaps = _plan_gaps(text, kb)
                if not gaps:
                    return text, kb
                print(f"  [trio:grounding-gate] REVISE — {'; '.join(gaps)}")
                text, kb = await _builder_plan(_grounding_revise_prompt(text, gaps))
            if _plan_gaps(text, kb):
                print(f"  [trio:grounding-gate] WARNING — still ungrounded after "
                      f"{max_ground_fixes} fixes; proceeding (bench is the final gate)")
            return text, kb

        # Initial plan — grounded before the Design Critic ever sees it.
        plan, _kb_reads = await _grounded_plan(f"""\
## Target kernel
{kernel_path}

## Profiling data (rocprofv3 PMC — measured this iteration)
{profile_data}

## Recent iterations
{history}

Using the profiling data above and the knowledge-base files in your Program
context, investigate and write ONE concrete, grounded plan now. No edits — plan
only.
""")

        # Substance review — LLM Design Critic, with its own revision budget.
        # Every substance re-plan goes back through _grounded_plan, so a revision
        # can never silently drop the KB grounding.
        design_v = "APPROVE"
        for rnd in range(max_revision_rounds + 1):
            design_out = await _run(design_system, design_tools, cwd, f"""\
## Target kernel
{kernel_path}

## Profiling data the plan should be grounded in (rocprofv3 PMC)
{profile_data}

## Builder's plan
{plan}

This plan is KB-grounded (the Builder Read knowledge-base files). Review its
SUBSTANCE — does BOTTLENECK actually follow from the PMC data, and is the
KB_BASIS guidance applied correctly (not hand-wavy)? Give your VERDICT.
""", label="design-critic")
            design_v = _verdict(design_out)
            print(f"  [trio:design-critic] {design_v} (round {rnd})")
            if design_v == "APPROVE" or rnd == max_revision_rounds:
                break
            plan, _kb_reads = await _grounded_plan(f"""\
## Target kernel
{kernel_path}

## Profiling data (rocprofv3 PMC — measured this iteration)
{profile_data}

## Your previous plan
{plan}

## Design Critic — VERDICT: {design_v}
{design_out}

Revise the plan to address the feedback. Treat BLOCKER items as mandatory. A
revision is still a plan: Read the relevant knowledge-base files again and keep
it grounded in the PROFILE data. Still ONE logical change. No edits — plan only.
""")

        if design_v != "APPROVE":
            raise RuntimeError(
                "trio design critic rejected the plan after "
                f"{max_revision_rounds + 1} review round(s)"
            )

        # ─── Phase 2: IMPLEMENT — Builder implements, Impl Critic reviews ───
        impl_out = await _run(builder_impl_system, impl_tools, cwd, f"""\
## Target kernel
{kernel_path}

## Approved plan (implement exactly this)
{plan}

Implement the plan now — exactly ONE logical change.
""", label="builder/impl")
        print(f"  [trio:impl] {_first_line(impl_out, 'IMPLEMENTED:') or _first_line(impl_out)}"[:170])

        impl_v = "APPROVE"
        for rnd in range(max_revision_rounds + 1):
            diff = await _kernel_diff(kernel_path, cwd)
            impl_critic_out = await _run(impl_system, impl_critic_tools, cwd, f"""\
## Target kernel
{kernel_path}

## Approved plan
{plan}

## Builder's implementation report
{impl_out}

## Host-captured kernel diff
{diff}

Review the supplied diff against the plan and give your VERDICT.
""", label="impl-critic")
            impl_v = _verdict(impl_critic_out)
            print(f"  [trio:impl-critic] {impl_v} (round {rnd})")
            if impl_v == "APPROVE" or rnd == max_revision_rounds:
                break
            impl_out = await _run(builder_impl_system, impl_tools, cwd, f"""\
## Target kernel
{kernel_path}

## Approved plan
{plan}

## Your implementation report
{impl_out}

## Implementation Critic — VERDICT: {impl_v}
{impl_critic_out}

Fix the edit to address the feedback (or justify why a concern does not apply).
Treat BLOCKER items as mandatory. Keep it to the ONE planned change.
""", label="builder/impl")
            print(f"  [trio:impl] fixed: {_first_line(impl_out, 'IMPLEMENTED:') or _first_line(impl_out)}"[:170])

        summary = (
            _first_line(impl_out, "IMPLEMENTED:")
            or _first_line(plan, "CHANGE:")
            or _first_line(impl_out)
            or "no rationale"
        )
        return f"[trio plan={design_v} impl={impl_v}] {summary}"[:200]

    return agent_fn
