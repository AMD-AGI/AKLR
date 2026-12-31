# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""``python -m kernelforge.cli``: the commands that run a campaign.

``forge-loop`` runs a campaign, ``forge-say`` talks to it while it runs; ``forge-ablate``, ``forge-finalize`` and
``forge-distill`` work on a finished one. The heavy modules are imported inside each command, so ``--help`` is quick.
"""

from __future__ import annotations

import asyncio
import functools
from pathlib import Path

import click

from kernelforge.utils.agent_session import TIMEOUT_SEC, AgentRuntime
from kernelforge.utils.campaign import CLEAR, post_message
from kernelforge.utils.timing import AnchorError, load_anchor, load_presentation

# --- options shared by the commands that run an agent ---------------------------------------------------------------


def agent_options(command):
    @click.option(
        "--model", default=None, help="The agent's model; a claude-* model runs Claude, any other Codex"
    )
    @click.option(
        "--agent-backend",
        type=click.Choice(["claude", "codex"]),
        default=None,
        help="The agent provider (default: from --model)",
    )
    @click.option("--agent-reasoning-effort", default=None, help="low, medium, high, xhigh or max")
    @click.option(
        "--agent-timeout-sec", type=click.IntRange(min=1), default=None, help="Timeout of one agent session"
    )
    @functools.wraps(command)
    def wrapped(*args, model, agent_backend, agent_reasoning_effort, agent_timeout_sec, **kwargs):
        runtime = AgentRuntime(
            model=model or "",
            backend=agent_backend or "",
            effort=(agent_reasoning_effort or "").strip().lower(),
            timeout_sec=agent_timeout_sec or TIMEOUT_SEC,
        )
        return command(*args, agent=runtime, **kwargs)

    return wrapped


# --- forge-loop -----------------------------------------------------------------------------------------------


def _load_external_baseline(path: str) -> tuple[float, dict[str, float]]:
    """The ``--baseline-json`` scoring anchor: its ``wall_ms`` and per-workload ``case_times``."""
    try:
        return load_anchor(path)
    except AnchorError as error:
        raise click.BadParameter(str(error)) from error


def _load_anchor_presentation(path: str) -> tuple[str, float | None]:
    """The ``label`` and ``serving_speedup`` a ``--baseline-json`` file gives its anchor, for the dashboard."""
    try:
        return load_presentation(path)
    except AnchorError as error:
        raise click.BadParameter(str(error)) from error


def _only_off(name: str):
    def check(_context, _parameter, value):
        if value:
            raise click.BadParameter(f"this engine keeps no shared knowledge store: give --no-{name}")
        return value

    return check


def _skill_folders(_context, _parameter, value):
    missing = [folder for folder in value if not (Path(folder) / "SKILL.md").is_file()]
    if missing:
        raise click.BadParameter(f"no SKILL.md in {', '.join(missing)}")
    return value


def _one_lane(_context, _parameter, value):
    if value != 1:
        raise click.BadParameter("this engine runs one agent a round: give --lanes 1")
    return value


@click.command("forge-loop")
@click.option("--workspace", required=True, type=click.Path(file_okay=False, resolve_path=True))
@click.option("--resume", is_flag=True, help="Resume the campaign stored in the workspace")
@click.option(
    "--kernel", default=None, type=click.Path(dir_okay=False, resolve_path=True), help="The kernel file"
)
@click.option(
    "--driver", default=None, type=click.Path(dir_okay=False, resolve_path=True), help="The task's driver"
)
@click.option(
    "--program-md-file",
    default=None,
    type=click.Path(exists=True, dir_okay=False, resolve_path=True),
    help="The task's brief",
)
@click.option("--source-files", default="", help="Comma-separated files of the kernel, the kernel among them")
@click.option("--kernel-backend", default=None, help="flydsl, triton, gluon or tlx")
@click.option("--git-branch", default=None, help="Branch to optimize on (default: forge-optimize)")
@click.option(
    "--gpu-target", default=None, help="ROCm architecture, e.g. gfx950 (also exported as GPU_TARGET)"
)
@click.option(
    "--paired-keep", is_flag=True, help="Time each candidate in pairs beside the kernel kept so far"
)
@click.option(
    "--early-stop",
    is_flag=True,
    help="Stop once the rounds that timed a candidate in the last --early-stop-window-hours of their time raised "
    "the best score by less than --early-stop-min-gain",
)
@click.option(
    "--early-stop-window-hours", default=3.0, show_default=True, type=click.FloatRange(min=0.0, min_open=True)
)
@click.option("--early-stop-min-gain", default=0.02, show_default=True, type=click.FloatRange(min=0.0))
@click.option(
    "--skill-dir",
    "skill_dirs",
    multiple=True,
    type=click.Path(exists=True, file_okay=False, resolve_path=True),
    callback=_skill_folders,
    help="A folder holding a SKILL.md, inlined in every round's program. Repeatable",
)
@click.option(
    "--baseline-json",
    default=None,
    type=click.Path(exists=True, dir_okay=False, resolve_path=True),
    help="Per-workload anchor times the score divides; default: the starting kernel",
)
@click.option("--max-hours", default=1.0, show_default=True, type=click.FloatRange(min=0.0, min_open=True))
@click.option(
    "--max-rounds",
    default=0,
    type=click.IntRange(min=0),
    help="Stop once the campaign has run this many rounds, resumes included (default: no cap)",
)
@click.option(
    "--model", default=None, help="The agent's model; a claude-* model runs Claude, any other Codex"
)
@click.option("--agent-backend", type=click.Choice(["claude", "codex"]), default=None)
@click.option("--agent-reasoning-effort", default=None, help="low, medium, high, xhigh or max")
@click.option("--gpu", default=None, help="Card for every process the campaign starts (HIP_VISIBLE_DEVICES)")
@click.option("--gpus", default="", help="Comma-separated cards; this engine works on the first")
@click.option(
    "--gpu-pool", default="", help="Comma-separated cards to move to when someone else takes the card"
)
@click.option("--gpu-free-vram-mb", default=1024, show_default=True, type=click.IntRange(min=0))
@click.option("--gpu-poll-sec", default=60, show_default=True, type=click.IntRange(min=1))
@click.option("--bench-timeout-sec", default=900, show_default=True, type=click.IntRange(min=1))
@click.option("--lanes", default=1, show_default=True, type=int, callback=_one_lane, help="Only 1")
@click.option("--experience-kb/--no-experience-kb", default=False, callback=_only_off("experience-kb"))
@click.option("--kb-warmstart/--no-kb-warmstart", default=False, callback=_only_off("kb-warmstart"))
@click.option("--pr-kb/--no-pr-kb", default=False, callback=_only_off("pr-kb"))
def forge_loop(**options) -> None:
    """Run ONE campaign on --kernel: each round the agent proposes a change, the driver checks it, it is timed and kept or
    reverted. Prints the campaign's result as JSON when it stops."""
    from kernelforge.utils.campaign import CampaignLockError
    from kernelforge.utils.gpu import GpuChoice, parse_cards
    from kernelforge.utils.loop import CampaignError, LoopSettings, result_json, run_campaign

    if options["resume"]:
        given = [name for name in ("kernel", "driver", "program_md_file") if options[name]]
        if given:
            raise click.UsageError(
                "--resume keeps the campaign's kernel, driver and brief: drop "
                + ", ".join(f"--{name.replace('_', '-')}" for name in given)
            )
    if options["baseline_json"]:
        _load_external_baseline(options["baseline_json"])
        _load_anchor_presentation(options["baseline_json"])
    gpu = (options["gpu"] or "").strip() or next(iter(parse_cards(options["gpus"])), "")
    settings = LoopSettings(
        workspace=Path(options["workspace"]),
        resume=options["resume"],
        kernel=options["kernel"] or "",
        driver=options["driver"] or "",
        program_md_file=options["program_md_file"] or "",
        source_files=options["source_files"],
        kernel_backend=options["kernel_backend"] or "",
        git_branch=options["git_branch"] or "",
        gpu_target=options["gpu_target"] or "",
        paired_keep=options["paired_keep"],
        early_stop=options["early_stop"],
        early_stop_window_hours=options["early_stop_window_hours"],
        early_stop_min_gain=options["early_stop_min_gain"],
        skill_dirs=tuple(options["skill_dirs"]),
        baseline_json=options["baseline_json"] or "",
        max_hours=options["max_hours"],
        max_rounds=options["max_rounds"],
        model=options["model"] or "",
        agent_backend=options["agent_backend"] or "",
        effort=options["agent_reasoning_effort"] or "",
        gpu=GpuChoice(
            gpu=gpu,
            pool=tuple(parse_cards(options["gpu_pool"])),
            free_vram_mb=options["gpu_free_vram_mb"],
            poll_sec=options["gpu_poll_sec"],
        ),
        bench_timeout_sec=options["bench_timeout_sec"],
    )
    if not Path(options["workspace"]).is_dir():
        raise click.BadParameter(f"{options['workspace']} is not a directory", param_hint="--workspace")
    try:
        result = run_campaign(settings)
    except CampaignLockError as error:
        raise click.ClickException(f"{error}: is forge-loop already running on it?") from error
    except CampaignError as error:
        raise click.ClickException(str(error)) from error
    click.echo(result_json(result))


# --- forge-say ------------------------------------------------------------------------------------------------


@click.command("forge-say")
@click.option(
    "--workspace",
    required=True,
    type=click.Path(exists=True, file_okay=False, resolve_path=True),
    help="Workspace of the campaign to message",
)
@click.option("--clear", is_flag=True, help="Withdraw every earlier message instead of posting one")
@click.argument("message", nargs=-1)
def forge_say(workspace: str, clear: bool, message: tuple[str, ...]) -> None:
    """Post MESSAGE to the campaign at --workspace.

    The loop reads it at the start of its next round and keeps it in front of the agent until --clear withdraws it.
    """
    text = CLEAR if clear else " ".join(message).strip()
    if not text:
        raise click.UsageError("give a message, or --clear")
    if clear and message:
        raise click.UsageError("--clear takes no message")
    click.echo(f"posted {post_message(workspace, text)}")


# --- forge-ablate ---------------------------------------------------------------------------------------------


@click.command("forge-ablate")
@click.option(
    "--workspace",
    required=True,
    type=click.Path(exists=True, file_okay=False, resolve_path=True),
    help="Workspace of a forge-loop campaign that is not running",
)
@click.option(
    "--pairs", default=3, show_default=True, type=click.IntRange(min=2), help="Pairs timed per change"
)
@click.option(
    "--null-control-pairs",
    default=5,
    show_default=True,
    type=click.IntRange(min=2),
    help="Pairs of the best kernel beside itself that set the noise floor",
)
@click.option(
    "--max-hours",
    default=2.0,
    show_default=True,
    type=click.FloatRange(min=0.0, min_open=True),
    help="Budget; changes not reached are marked skipped_budget",
)
@click.option(
    "--verify-below",
    default=0.02,
    show_default=True,
    type=click.FloatRange(min=0.0),
    help="Time again a round whose recorded paired lower bound gains less than this; others are priced from it",
)
@click.option(
    "--gpus",
    default="",
    help="Comma-separated cards (HIP_VISIBLE_DEVICES); this engine times on the first (default: the inherited card)",
)
@click.option(
    "--bench-timeout-sec",
    default=900,
    show_default=True,
    type=click.IntRange(min=1),
    help="Timeout of one benchmark run",
)
def forge_ablate(
    workspace: str,
    pairs: int,
    null_control_pairs: int,
    max_hours: float,
    verify_below: float,
    gpus: str,
    bench_timeout_sec: int,
) -> None:
    """Time each kept round beside the kept version before it. Writes forge_experiments/ablation.json and
    ablation.md."""
    from kernelforge.utils.ablation import ABLATION_MD, AblationError, ablate
    from kernelforge.utils.campaign import Campaign, CampaignLockError
    from kernelforge.utils.gpu import parse_cards

    try:
        ablate(
            workspace,
            pairs=pairs,
            null_pairs=null_control_pairs,
            max_hours=max_hours,
            gpus=tuple(parse_cards(gpus)),
            timeout_sec=bench_timeout_sec,
            verify_below=verify_below,
        )
    except CampaignLockError as error:
        raise click.ClickException(f"{error}: stop forge-loop before ablating") from error
    except AblationError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"ablation: {Campaign(workspace).root / ABLATION_MD}")


# --- forge-finalize -------------------------------------------------------------------------------------------


@click.command("forge-finalize")
@click.option(
    "--workspace",
    required=True,
    type=click.Path(exists=True, file_okay=False, resolve_path=True),
    help="Workspace of a forge-loop campaign that is not running",
)
@click.option(
    "--author",
    default="",
    help="'Name <email>' that authors and commits the delivered commit (default: the workspace's git identity)",
)
@click.option(
    "--lint",
    "lint_commands",
    multiple=True,
    help="A check the delivered sources must pass, run with their paths appended. Repeatable; one that already "
    "failed on the starting kernel is reported, not held against the review",
)
@click.option(
    "--review-guide",
    "guides",
    multiple=True,
    type=click.Path(exists=True, dir_okay=False, resolve_path=True),
    help="A file of the kernel repository's own rules for its language, read by the review first. Repeatable",
)
@click.option(
    "--review-rounds",
    default=2,
    show_default=True,
    type=click.IntRange(min=1),
    help="Review sessions at most; another runs only while lint findings remain",
)
@click.option(
    "--pairs",
    default=3,
    show_default=True,
    type=click.IntRange(min=2),
    help="Pairs that time the reviewed kernel beside the best",
)
@click.option("--gpu", default=None, help="Card the checks and timing run on (HIP_VISIBLE_DEVICES)")
@click.option(
    "--bench-timeout-sec",
    default=900,
    show_default=True,
    type=click.IntRange(min=1),
    help="Timeout of one benchmark or correctness run",
)
@agent_options
def forge_finalize(
    workspace: str,
    author: str,
    lint_commands: tuple[str, ...],
    guides: tuple[str, ...],
    review_rounds: int,
    pairs: int,
    gpu: str | None,
    bench_timeout_sec: int,
    agent,
) -> None:
    """Review the campaign's kept change as a whole, check and time it, and squash its rounds into one commit.

    Writes forge_experiments/finalize.json and finalize.md; the per-round commits stay on the forge-history branch.
    """
    from kernelforge.utils.campaign import Campaign, CampaignLockError
    from kernelforge.utils.finalize import FINALIZE_MD, DeliveryOptions, FinalizeError, finalize_campaign
    from kernelforge.utils.gpu import GpuChoice

    GpuChoice(gpu=(gpu or "").strip()).pin()
    options = DeliveryOptions(
        author=author,
        lint_commands=lint_commands,
        guides=guides,
        review_rounds=review_rounds,
        pairs=pairs,
        timeout_sec=bench_timeout_sec,
    )
    try:
        report = asyncio.run(finalize_campaign(workspace, runtime=agent, options=options))
    except CampaignLockError as error:
        raise click.ClickException(f"{error}: stop forge-loop before finalizing") from error
    except FinalizeError as error:
        raise click.ClickException(str(error)) from error
    gates = report["gates"]
    click.echo(
        f"delivered {report['final_commit'][:12]}; review {'kept' if gates['kept'] else 'not kept: ' + gates['reason']}"
    )
    click.echo(f"finalize: {Campaign(workspace).root / FINALIZE_MD}")


# --- forge-distill --------------------------------------------------------------------------------------------


@click.command("forge-distill")
@click.option(
    "--workspace",
    required=True,
    type=click.Path(exists=True, file_okay=False, resolve_path=True),
    help="Workspace of a finished forge-loop campaign, best after forge-ablate and forge-finalize",
)
@click.option(
    "--skill-dir",
    required=True,
    type=click.Path(exists=True, file_okay=False, resolve_path=True),
    help="The skill to propose edits to (a folder with SKILL.md); it is copied, never edited",
)
@click.option(
    "--out",
    default=None,
    type=click.Path(file_okay=False, resolve_path=True),
    help="Where the patch, its report and the edited copy go (default: <workspace>/forge_experiments/knowledge_patch)",
)
@click.option(
    "--reference",
    "references",
    multiple=True,
    type=click.Path(exists=True, file_okay=False, resolve_path=True),
    help="A source tree the curator may read to check a claim. Repeatable",
)
@click.option(
    "--guide",
    "guides",
    multiple=True,
    help="A file of the skill, by its path inside it, that holds the skill's own rules for adding to it. Repeatable",
)
@click.option(
    "--lint",
    "lint_commands",
    multiple=True,
    help="A check the files the patch adds or changes must pass, run in the edited copy with their paths appended; "
    "{repo} stands for the skill's repository root. Repeatable",
)
@agent_options
def forge_distill(
    workspace: str,
    skill_dir: str,
    out: str | None,
    references: tuple[str, ...],
    guides: tuple[str, ...],
    lint_commands: tuple[str, ...],
    agent,
) -> None:
    """Audit what the campaign learned against the skill and write the edits worth making as a patch to review.

    Writes knowledge_patch.diff (applies with `git apply` from the skill's repository root), distill.md and
    distill.json. The skill itself is left as it is.
    """
    from kernelforge.utils.distill import DistillError, distill_campaign

    target = Path(out) if out else Path(workspace) / "forge_experiments" / "knowledge_patch"
    try:
        result = asyncio.run(
            distill_campaign(
                workspace,
                skill_dir=skill_dir,
                out=target,
                runtime=agent,
                references=references,
                guides=guides,
                lint_commands=lint_commands,
            )
        )
    except DistillError as error:
        raise click.ClickException(str(error)) from error
    if result["failed"]:
        raise click.ClickException(f"the curator failed; nothing to review in {target}")
    click.echo(Path(result["patch"]).read_text() or "No edit proposed.")
    click.echo(f"proposed edits to {len(result['files'])} file(s), not applied: {result['patch']}")
    click.echo(f"evidence and rejected candidates: {result['report']}")
    if result["lint"]:
        click.echo(f"lint fails on the edited files: {', '.join(result['lint'])}; see the report")


# --- the group ------------------------------------------------------------------------------------------------------


@click.group()
def cli() -> None:
    """KernelForge (kernel_agents engine): optimize the kernel of one task workspace."""


for command in (forge_loop, forge_say, forge_ablate, forge_finalize, forge_distill):
    cli.add_command(command)


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
