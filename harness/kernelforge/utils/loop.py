# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""forge-loop on the kernel_agents engine: its ``IterationLoop`` and flat agent, run on an AKLR task.

The engine proposes, checks, times and keeps or reverts one candidate a round. This module gives it the AKLR driver
through ``driver_adapter.py``, stops it on ``.stop``, ``--max-hours``, ``--max-rounds`` and ``--early-stop``, hands
each round the operator's messages, the skills and the lesson to write, and records each round where AKLR's tools
read it.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from kernelforge.utils.agent_session import provider_of
from kernelforge.utils.campaign import Campaign, OperatorInbox, write_atomic
from kernelforge.utils.gpu import DEVICE_ENV, STOPPED_WAITING, GpuChoice, free_card
from kernelforge.utils.timing import (
    ARM_RUNS,
    MAX_PAIRS,
    NULL_PAIRS,
    git,
    load_anchor,
    load_presentation,
    run_git,
    tree_of,
)

ADAPTER = Path(__file__).resolve().with_name("driver_adapter.py")
FELLOWS = {
    "flydsl": "flydsl-fellow",
    "triton": "triton-fellow",
    "gluon": "triton-fellow",
    "tlx": "triton-fellow",
}
# A round is the agent's turn plus the engine's checks; the time budget, not this, bounds a session.
ROUND_SEC = 9000
NOISE_FLOOR_PCT = 2.0
PAIRS = 3
OPERATOR_PRIORITY = (
    "[OPERATOR] Messages from the person running this campaign, the latest last: follow them over your own plan, "
    "never over correctness, the program's rules or this loop's measurements."
)
EFFORTS = ("low", "medium", "high", "xhigh", "max")


class CampaignError(RuntimeError):
    """A campaign that cannot start or resume as asked."""


@dataclass
class LoopSettings:
    """What one forge-loop session is given."""

    workspace: Path
    resume: bool = False
    kernel: str = ""
    driver: str = ""
    program_md_file: str = ""
    source_files: str = ""
    kernel_backend: str = ""
    git_branch: str = ""
    gpu_target: str = ""
    paired_keep: bool = False
    early_stop: bool = False
    early_stop_window_hours: float = 3.0
    early_stop_min_gain: float = 0.02
    skill_dirs: tuple[str, ...] = ()
    baseline_json: str = ""
    max_hours: float = 1.0
    max_rounds: int = 0
    model: str = ""
    agent_backend: str = ""
    effort: str = ""
    gpu: GpuChoice = field(default_factory=GpuChoice)
    bench_timeout_sec: int = 900


def _relative(workspace: Path, path: str) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(workspace).as_posix()
    except ValueError as error:
        raise CampaignError(f"{path} is not inside the workspace {workspace}") from error


def _skill_section(folder: str) -> str:
    """A skill's SKILL.md, its front matter left out, under the folders its relative paths resolve against."""
    root = Path(folder)
    text = (root / "SKILL.md").read_text(encoding="utf-8", errors="replace")
    if text.startswith("---"):
        end = text.find("\n---", 3)
        text = text[end + 4 :] if end != -1 else text
    repository = next((parent for parent in root.parents if (parent / ".git").exists()), None)
    where = f"base: `{root}`" + (f"; a path relative to its repository: `{repository}`" if repository else "")
    return f"### {root.name}/SKILL.md ({where})\n\n{text.strip()}\n"


def program_addendum(record: dict, *, paired: bool) -> str:
    """What every round's agent is told about this campaign, after the task's own program.md."""
    files = ", ".join(record["source_files"])
    skills = "\n".join(_skill_section(path) for path in record.get("skill_dirs") or [])
    judged = (
        "Each candidate is timed in pairs beside the kernel kept so far, each pair in a random order, and is kept "
        "only when the pairs show it faster, at 95% confidence, by more than two runs of the kept kernel differ."
        if paired
        else f"A candidate is kept only when it is faster than the kernel kept so far by more than {NOISE_FLOOR_PCT:g}%."
    )
    dialect = {
        "gluon": "\n- The kernel is written in Gluon, Triton's lower-level dialect: the Triton pages apply, and Gluon's "
        "own layout and memory APIs are in the installed triton package (triton/experimental/gluon).",
        "tlx": "\n- The kernel is written in TLX: Triton plus its low-level extension, triton.language.extra.tlx. The "
        "Triton pages apply, and the TLX skill covers what the extension adds. Use TLX for the main compute on every "
        "workload, small M included; use plain Triton only for trivial helpers. The TLX rule: a round is kept only when "
        "the entry launches (kernel[grid](...)) a @triton.jit kernel that calls TLX ops, such as tlx.local_alloc, "
        "tlx.async_load, tlx.local_load or tlx.warp_pipeline_stage, and calls no library compute (a torch GEMM, "
        "convolution or attention, or an aiter op).",
    }.get(record.get("kernel_backend"), "")
    knowledge = (
        f"""
## Knowledge
Each skill's SKILL.md is below and applies to every round: follow it, and before you edit, read the pages it routes
to for the direction you take; the pages are not inlined. A path it gives relative to its own folder resolves against
its base, and a sibling skill it links as `../<name>/SKILL.md` is in the same parent folder.

{skills}"""
        if skills
        else ""
    )
    return f"""

## How this campaign judges a round (AKLR)
- You may edit only the kernel's files: {files}. Never edit driver.py, program.md or .gitignore.
- `python driver.py` checks the kernel with AKLR on every workload and prints `allclose: True` only when all pass;
  one wrong workload rejects the candidate. `python driver.py --bench-mode` times it and prints `case_ms:` lines.
- The score is the mean over the workloads of the anchor's time over the kernel's. {judged}{dialect}
{knowledge}
## Your round's lesson
Each round names a lesson file under forge_experiments/lessons/. Before you end your turn, write it with a Bash
heredoc (`cat > <path> <<'EOF'` ... `EOF`): a factual record of every direction you tried this round, what each
measured, and whether it was finished. Give these lines of their own:
- `Book: matched <page> §<section>` for a question a skill page answered, `Book: no-match <the question>` for one no
  page answered, or exactly `Book: none` if you consulted no page.
- `NEGATIVES:` the directions that measured worse than where you started, or `NEGATIVES: none`.
- `HELD-FIXED:` the constants you held fixed while measuring each worse direction.
- `DISPROOF:` for a claim that a direction cannot be reached: `tested`, `disproved` or `untested`, with the cheapest
  experiment that would show it false; `DISPROOF: none` if you claim no such thing.
Write no recommendation for later rounds; the loop appends what it measured.
"""


# What a tool call writes is no read: a Write's or an Edit's text, and the command that writes a round's lesson, whose
# `Book: matched` lines name the pages the round says it used.
WRITTEN = {"content", "new_string", "old_string", "new_source"}


class ToolInputs:
    """What the agent's tool calls were given (a Bash command, a Read's path), noted as the SDK's messages pass on to
    the run's usage: the engine's agent keeps only the paths of Read, Grep and Glob."""

    def __init__(self, usage):
        self.usage = usage
        self.texts: list[str] = []

    def _note_texts(self, texts) -> None:
        self.texts.extend(text for text in texts if isinstance(text, str) and "/lessons/iter_" not in text)

    def add_from_message(self, message) -> bool:
        content = getattr(message, "content", None)
        for block in content if isinstance(content, list) else []:
            given = getattr(block, "input", None)
            if getattr(block, "name", None) and isinstance(given, dict):
                texts = [
                    value for key, value in given.items() if isinstance(value, str) and key not in WRITTEN
                ]
                self._note_texts(texts)
        return self.usage.add_from_message(message)

    def add_tool_inputs(self, inputs) -> None:
        """Codex hands over its read-tool and executed-command inputs before its knowledge-base path filter."""
        self._note_texts(inputs)

    def __getattr__(self, name: str):
        """The rest of the run's usage as it is: Codex adds each turn with ``add_usage``."""
        return getattr(self.usage, name)


class RoundAgent:
    """The engine's flat agent, given the round's card, the operator's messages and its lesson file first; what it
    leaves outside the kernel's files is undone before the engine commits and checks the round."""

    def __init__(self, inner, campaign: Campaign, choice: GpuChoice, tools: ToolInputs | None = None):
        self.inner = inner
        self.tools = tools
        self.campaign = campaign
        self.choice = choice
        self.inbox = OperatorInbox(campaign.workspace)
        self.loop = None
        self.reads_this_call: list[str] = []
        self.no_candidate_status = ""
        self.last_rewrite_reason = ""
        self.benches_seen = len(campaign.benches())

    async def pick_card(self, number: int = 0) -> bool:
        """Move to a free card of the pool when the current one is taken; False when ``.stop`` came while every
        card was taken. A wait for the pool and a move to another card are each recorded as an event."""
        current = os.environ.get(DEVICE_ENV, self.choice.gpu)

        def waiting(taken: list[str]) -> None:
            print(f"  [gpu] every card of the pool is taken: {taken}")
            self.campaign.event("gpu_wait", iter=number, taken=taken)

        card = await free_card(
            self.choice,
            current,
            on_wait=waiting,
            should_stop=lambda: (self.campaign.workspace / ".stop").exists(),
        )
        if card is None:
            return False
        if card and card != current:
            print(f"  [gpu] card {current} is taken; moving to card {card}")
            self.campaign.event("gpu_switch", iter=number, previous=current, card=card)
            os.environ[DEVICE_ENV] = card
        return True

    async def __call__(self, kernel_path: str, history: str) -> str:
        number = self.loop.round_number(len(self.loop.results) + 1) if self.loop else 1
        self.reads_this_call, self.no_candidate_status, self.last_rewrite_reason = [], "", ""
        if self.tools:
            self.tools.texts.clear()
        if not await self.pick_card(number):
            self.no_candidate_status = STOPPED_WAITING
            return "stopped while every card of the pool was taken"
        if self.loop and not self.loop.start_work():
            self.no_candidate_status = STOPPED_WAITING
            return "not enough time for a round after acquiring the card"
        for message in self.inbox.consume(number):
            self.campaign.event(
                "operator_message_consumed", iter=number, name=message.name, text=message.text
            )
        guidance = [f"[OPERATOR] {text}" for text in reversed(self.inbox.active_guidance())]
        lines = [OPERATOR_PRIORITY, *guidance] if guidance else []
        timed = self.campaign.benches()[self.benches_seen :]
        self.benches_seen += len(timed)
        lines += [f"[TIMING] The last candidate: {entry['paired']}" for entry in timed if "paired" in entry]
        if self.campaign.load().get("skill_dirs"):
            recent = self.campaign.recent_skill_reads()
            if recent:
                lines.append(
                    "[SKILLS] Skill files the recent rounds opened: "
                    + "; ".join(f"iteration {it}: {', '.join(reads) or 'none'}" for it, reads in recent)
                )
        interrupted = self.campaign.state / f"interrupted_iter_{number:03d}.diff"
        if interrupted.is_file():
            lines.append(
                f"[RESUME] This round was interrupted once before it was judged; the changes it had made are saved "
                f"in {interrupted}: reapply them if they still serve."
            )
        lines.append(
            f"[LESSON] This is round {number}; write its lesson to {self.campaign.lesson_path(number)}"
        )
        self.campaign.lessons.mkdir(parents=True, exist_ok=True)
        head = git(self.campaign.workspace, "rev-parse", "HEAD")
        anchor = self.campaign.anchor_file.read_bytes() if self.campaign.anchor_file.is_file() else None
        noise_floor = (
            self.campaign.noise_floor_file.read_bytes() if self.campaign.noise_floor_file.is_file() else None
        )
        try:
            rationale = await self.inner(kernel_path, "\n".join([*lines, history]))
        finally:
            self.reads_this_call = [
                *(getattr(self.inner, "reads_this_call", []) or []),
                *(self.tools.texts if self.tools else []),
            ]
            self.no_candidate_status = str(getattr(self.inner, "no_candidate_status", "") or "")
            self.last_rewrite_reason = str(getattr(self.inner, "last_rewrite_reason", "") or "")
            if self.tools:
                self.campaign.note_spend(self.tools.usage.totals())
        undone = confine_edits(self.campaign, head, anchor, noise_floor)
        if undone:
            print(f"  [scope] undid the edits outside the kernel's files: {', '.join(undone)}")
            self.campaign.event("out_of_scope_edits_undone", iter=number, paths=undone)
        return rationale


_UNSET = object()


def confine_edits(
    campaign: Campaign,
    head: str,
    anchor: bytes | None,
    noise_floor: bytes | None | object = _UNSET,
) -> list[str]:
    """Undo what a round's agent did beyond editing the kernel's files: commits it made, edits to any other file
    (``driver.py``, ``program.md``, ``.gitignore`` among them), the anchor rewritten, and a rewritten or created noise
    floor. What it undid."""
    workspace = campaign.workspace
    allowed = set(campaign.load()["source_files"])
    undone: list[str] = []
    if git(workspace, "rev-parse", "HEAD") != head:
        run_git(workspace, "reset", "-q", "--soft", head, check=True)
        undone.append(f"commits past {head[:12]}")
    run_git(workspace, "reset", "-q", check=True)
    # Tracked files first: with .gitignore restored, the campaign's own files are ignored again, not the agent's.
    for untracked in (False, True):
        status = git(workspace, "status", "--porcelain", "-z", "-uall", "--no-renames", strip=False)
        for entry in filter(None, status.split("\0")):
            code, path = entry[:2], entry[3:]
            if path in allowed or (code == "??") != untracked:
                continue
            if untracked:
                (workspace / path).unlink(missing_ok=True)
            else:
                run_git(workspace, "checkout", "-q", head, "--", path, check=True)
            undone.append(path)
    snapshots = [(campaign.anchor_file, anchor)]
    if noise_floor is not _UNSET:
        snapshots.append((campaign.noise_floor_file, noise_floor))
    for path, saved in snapshots:
        exists = path.is_symlink() or path.exists()
        if saved is None:
            if exists:
                path.unlink(missing_ok=True)
                undone.append(path.relative_to(workspace).as_posix())
            continue
        if path.is_symlink() or not path.is_file() or path.read_bytes() != saved:
            if exists:
                path.unlink(missing_ok=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(saved)
            undone.append(path.relative_to(workspace).as_posix())
    return undone


def _start_record(settings: LoopSettings, campaign: Campaign) -> dict:
    workspace = settings.workspace
    for name, value in (("--kernel", settings.kernel), ("--driver", settings.driver)):
        if not value:
            raise CampaignError(f"a new campaign needs {name}")
    kernel = _relative(workspace, settings.kernel)
    sources = [s.strip() for s in settings.source_files.replace("\n", ",").split(",") if s.strip()]
    sources = [_relative(workspace, str(workspace / s)) for s in sources] or [kernel]
    if kernel not in sources:
        sources.insert(0, kernel)
    if git(workspace, "status", "--porcelain"):
        raise CampaignError("the workspace has uncommitted changes")
    return {
        "engine": "kernelforge",
        "kernel": kernel,
        "driver": _relative(workspace, settings.driver),
        "program_md_file": str(Path(settings.program_md_file).resolve()) if settings.program_md_file else "",
        "source_files": sources,
        "kernel_backend": settings.kernel_backend or "flydsl",
        "git_branch": settings.git_branch or "forge-optimize",
        "base_commit": git(workspace, "rev-parse", "HEAD"),
        "created": time.time(),
        "sessions": [],
    }


def _anchor(settings: LoopSettings, campaign: Campaign, record: dict) -> None:
    """The scores' anchor: ``--baseline-json`` when given at the start, else the starting kernel when first timed."""
    if campaign.anchor_file.is_file() or not settings.baseline_json:
        record.setdefault("anchor", {"label": "the starting kernel", "serving_speedup": None})
        return
    load_anchor(settings.baseline_json)
    label, serving = load_presentation(settings.baseline_json)
    campaign.state.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(settings.baseline_json, campaign.anchor_file)
    record["anchor"] = {
        "label": label,
        "serving_speedup": serving,
        "source": str(Path(settings.baseline_json)),
    }


def _set_aside_interrupted(campaign: Campaign, best: str) -> None:
    """Save the unjudged edits a lost session left (in the tree or in a candidate commit) beside the round that runs
    again, as Hyperloom's KernelForge did (465168ca); the workspace goes back to ``best`` after."""
    workspace = campaign.workspace
    # Include new declared sources before the reset and clean. Do not capture unrelated scratch files.
    sources = set(campaign.load().get("source_files", ()))
    untracked = git(workspace, "ls-files", "--others", "-z", "--", *sorted(sources), strip=False)
    added = sources.intersection(untracked.split("\0"))
    if added:
        git(workspace, "add", "-f", "--intent-to-add", "--", *sorted(added))
    patch = git(workspace, "diff", "--binary", best, strip=False)
    if not patch.strip():
        return
    number = len(campaign.rounds()) + 1
    path = campaign.state / f"interrupted_iter_{number:03d}.diff"
    write_atomic(path, patch)
    files = [line for line in git(workspace, "diff", "--name-only", best).splitlines() if line]
    campaign.event("interrupted_round_set_aside", iter=number, diff=str(path), files=files)
    print(f"  [resume] round {number} was interrupted before it was judged; its changes are in {path}")


def _back_to_best(campaign: Campaign) -> None:
    """A session that died mid-round left a candidate: put the workspace back at the kernel last kept."""
    workspace = campaign.workspace
    best = campaign.best().get("commit") or campaign.load()["base_commit"]
    _set_aside_interrupted(campaign, best)
    run_git(workspace, "reset", "-q", "--hard", check=True)
    run_git(workspace, "clean", "-q", "-fd", check=True)
    if tree_of(workspace, "HEAD") != tree_of(workspace, best):
        run_git(workspace, "reset", "-q", "--hard", best, check=True)


def _ensure_identity(workspace: Path) -> None:
    """The engine commits each candidate with plain ``git commit``: without an identity every commit would fail."""
    for key, value in (("user.name", "forge-loop"), ("user.email", "forge-loop@local")):
        if not run_git(workspace, "config", key).stdout.strip():
            run_git(workspace, "config", key, value, check=True)


def _config(settings: LoopSettings, campaign: Campaign, record: dict):
    from kernel_agents.config import Config

    provider = provider_of(settings.model, settings.agent_backend)
    model = {"model": settings.model} if provider == "claude" and settings.model else {}
    if provider == "codex" and settings.model:
        model = {"codex_model": settings.model}
    effort = (settings.effort or "medium").strip().lower()
    if effort not in EFFORTS:
        raise CampaignError(f"--agent-reasoning-effort must be one of {', '.join(EFFORTS)}")
    config = Config.from_env(
        provider=provider,
        gpu_target=settings.gpu_target or os.environ.get("GPU_TARGET") or "gfx950",
        workspace=str(campaign.workspace),
        lean_effort=effort,
        lean_max_program_chars=200_000,
        lean_max_history_chars=16_000,
        lean_claude_disable_bash=False,
        codex_patch_only=False,
        codex_forbid_deterministic_tests=False,
        precedent_search=False,
        **model,
    )
    config.experiments_dir = campaign.state / "experiments"
    config.knowledge_dir = campaign.state / "knowledge"
    config.knowledge_dir.mkdir(parents=True, exist_ok=True)
    return config


def _environment(settings: LoopSettings, campaign: Campaign, record: dict) -> None:
    """What the driver adapter reads, set before the engine is imported: its bench module reads its timeout then."""
    pairs = PAIRS if settings.paired_keep else 0
    bench_timeout = settings.bench_timeout_sec
    outer_timeout = (
        bench_timeout * (2 * (NULL_PAIRS + MAX_PAIRS) + 1) if pairs else bench_timeout * ARM_RUNS
    ) + 120
    os.environ.update(
        {
            "AKLR_FORGE_DRIVER": str(campaign.workspace / record["driver"]),
            "AKLR_FORGE_STATE": str(campaign.state),
            "AKLR_FORGE_PAIRS": str(pairs),
            "AKLR_FORGE_TIMEOUT": str(bench_timeout),
            "AKLR_FORGE_INCUMBENT": "",
            "AKLR_FORGE_INCUMBENT_MS": "",
            "FORGE_BENCH_TIMEOUT_SEC": str(outer_timeout),
        }
    )
    if settings.gpu_target:
        os.environ["GPU_TARGET"] = settings.gpu_target


def _program(record: dict, settings: LoopSettings) -> str:
    workspace = Path(record["workspace"])
    path = Path(record["program_md_file"]) if record.get("program_md_file") else workspace / "program.md"
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    return text + program_addendum(record, paired=settings.paired_keep)


async def _run(settings: LoopSettings, campaign: Campaign, record: dict) -> dict:
    from kernel_agents.loop.runner import IterationConfig
    from kernel_agents.orchestrator.agent import make_agent_fn
    from kernel_agents.tracker import ExperimentTracker
    from kernel_agents.tracker.usage import UsageAccumulator

    from kernelforge.utils.iteration import AklrIterationLoop

    config = _config(settings, campaign, record)
    workspace = campaign.workspace
    fellow = FELLOWS.get(record["kernel_backend"], "triton-fellow")
    iter_config = IterationConfig(
        kernel_file=str(workspace / record["kernel"]),
        driver_script=str(ADAPTER),
        max_iterations=10**9,
        max_time_hours=settings.max_hours,
        time_per_iteration_sec=ROUND_SEC,
        # Paired, the driver adapter judges a candidate: only one it kept reports a time under the kept kernel's.
        noise_floor_pct=0.0 if settings.paired_keep else NOISE_FLOOR_PCT,
        git_branch=record["git_branch"],
        workspace_dir=str(workspace),
        decision_workspace=str(campaign.state),
        backend=record["kernel_backend"],
        fellow=fellow,
        warm_start=False,
        # Every correct candidate is timed: a few changed lines can be a new tile table or launch geometry.
        small_change_escalate_after=0,
        pmc_environment={"AKLR_FORGE_PROFILE_RUN": "1"},
    )
    usage = UsageAccumulator()
    tools = ToolInputs(usage)
    inner = make_agent_fn(config, _program(record, settings), fellow_name=fellow, usage=tools)
    agent = RoundAgent(inner, campaign, settings.gpu, tools)
    loop = AklrIterationLoop(
        iter_config,
        ExperimentTracker(config.experiments_dir),
        config,
        campaign=campaign,
        offset=len(campaign.rounds()),
        settings=settings,
        agent=agent,
    )
    agent.loop = loop
    started = len(campaign.rounds())
    campaign.write_run_state(None)
    # The baseline is timed and profiled before the first round: on a free card of the pool too.
    await agent.pick_card()
    await loop.run(agent, usage=usage)
    campaign.note_spend(usage.totals())
    reason = loop.stop_reason or loop.termination_reason or "ended"
    campaign.write_run_state(reason)
    best = campaign.best()
    campaign.event("run_terminated", reason=reason, best_mean_case_speedup=best.get("mean_case_speedup"))
    campaign.publish_dashboard()
    rounds = campaign.rounds()
    return {
        "workspace": str(workspace),
        "engine": "kernelforge",
        "termination_reason": reason,
        "rounds_this_session": len(rounds) - started,
        "rounds": len(rounds),
        "kept": sum(1 for entry in rounds if entry.get("kept")),
        "start_mean_case_speedup": campaign.load().get("start_speedup"),
        "best": best,
        "llm_usage": usage.totals(),
        "dashboard": str(campaign.root / "dashboard.html"),
    }


def run_campaign(settings: LoopSettings) -> dict:
    """Start or resume the campaign in ``settings.workspace`` and run it until it stops; its result."""
    settings.workspace = settings.workspace.resolve()
    campaign = Campaign(settings.workspace)
    with campaign.lock():
        record = campaign.load()
        if settings.resume:
            if not record:
                raise CampaignError(f"no campaign to resume in {settings.workspace}")
            _back_to_best(campaign)
        else:
            if record:
                raise CampaignError(f"{settings.workspace} already holds a campaign: give --resume")
            record = _start_record(settings, campaign)
        record["workspace"] = str(settings.workspace)
        if settings.skill_dirs or not settings.resume:
            record["skill_dirs"] = [str(Path(path).resolve()) for path in settings.skill_dirs]
        if record["kernel_backend"] == "flydsl" and not record.get("skill_dirs"):
            print("  [knowledge] no --skill-dir: the agent will not see the book's FlyDSL technique")
        _anchor(settings, campaign, record)
        record["sessions"].append(
            {
                "started": time.time(),
                "max_hours": settings.max_hours,
                "model": settings.model,
                "argv": sys.argv[1:],
            }
        )
        campaign.save(record)
        _ensure_identity(settings.workspace)
        settings.gpu.pin()
        _environment(settings, campaign, record)
        return asyncio.run(_run(settings, campaign, record))


def result_json(result: dict) -> str:
    return json.dumps(result, indent=2)
