# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""forge-distill: turn what a finished campaign learned into a proposed patch to the skill its agents read.

An agent edits a copy of the skill from the campaign's evidence: what each kept round was worth, each round's lesson,
the delivery review and the delivered change. The patch is written for a maintainer to review; the skill itself is
left as it is.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from kernelforge.utils.agent_session import AgentRuntime, run_session
from kernelforge.utils.campaign import Campaign, write_report
from kernelforge.utils.finalize import FINALIZE_JSON, HISTORY_BRANCH, lint_failures, report_of
from kernelforge.utils.timing import run_git

REPORT_HEADING = "## Distillation report"
PATCH_NAME, REPORT_NAME, RESULT_NAME = "knowledge_patch.diff", "distill.md", "distill.json"

_ROLE = (
    "You curate a shared GPU-kernel optimization skill. From the evidence one finished optimization campaign left, "
    "you propose the few edits that would change what the next engineer does on another kernel, each one checked. "
    "A maintainer reviews your patch and decides; you edit only the copy of the skill you are given."
)


class DistillError(RuntimeError):
    """The skill or the campaign cannot be distilled as given."""


def _writing_rules(guides: tuple[str, ...]) -> tuple[str, str, str, str]:
    if not guides:
        return (
            '4. Numbers this campaign measured are marked "(field)" and given as an order of magnitude; a number you '
            "inferred rather than measured says so.",
            "5. Cards carry no dates, campaign names, iteration numbers or source citations; the evidence goes in your "
            "report.",
            "7. Edit the card where the topic lives, in its style; create a card only when none fits, and route it from "
            "SKILL.md.",
            "the mechanism, the numbers behind it and the caveats go in your report, not in the card.",
        )
    listed = ", ".join(guides)
    return (
        f"4. A number this campaign measured is written down the way {listed} says, with its conditions where it "
        "puts them; a number you inferred rather than measured says so.",
        "5. Cards carry no account of the campaign; what each edit rests on also goes in your report.",
        f"7. Edit the card where the topic lives, in its style; a page no card fits goes where {listed} puts new "
        "pages, from its template.",
        "the mechanism and the caveats go in your report.",
    )


def distill_prompt(
    *,
    copy: str,
    workspace: str,
    base: str,
    delivered: str,
    history: str,
    references: tuple[str, ...],
    guides: tuple[str, ...],
) -> str:
    listed = "\n".join(f"- {path}" for path in references) or "- the installed packages themselves"
    numbers, citations, placement, detail = _writing_rules(guides)
    own_rules = (
        f"\nThe skill's own rules for adding to it: {', '.join(guides)}. Read them before you edit; where they "
        "and the rules below differ, they win.\n"
        if guides
        else ""
    )
    return f"""The skill to improve is the copy at {copy}; its entry is SKILL.md. Read SKILL.md and the cards it \
routes to before you write anything. Edit nothing outside that directory, and run no command that deletes or changes \
anything outside it: a card's own cleanup commands (a cache wipe, a glob) are text to check, not steps to run. Compile \
or probe in a new directory beside the copy.

The campaign's evidence, in {workspace}:
- forge_experiments/ablation.md: what each kept round gained beside the version before it (pays, within noise, hurts).
- forge_experiments/lessons/iter_NNN.md: each round's own account of what it tried, measured and ruled out, kept or \
not. Its `Book: no-match` lines name questions the round looked up in the skill and found unanswered.
- forge_experiments/finalize.md: the delivery review.
- program.md: the task. The delivered change: `git -C {workspace} diff {base} {delivered}`; round by round: \
`git -C {workspace} log -p {base}..{history}`.
Read-only references for checking claims:
{listed}
{own_rules}
What enters the skill (audit each candidate; do not copy):
1. General, not this kernel's tuned configuration: a lever, a mechanism, a pitfall, a dead end or a measurement fact \
that would change what someone does on another kernel. One shape's best tile or split count is not knowledge.
2. Not already there: search the skill first. Where it already says the same, add nothing; where the campaign's \
measurements contradict it, propose a correction.
3. Checked: an API, symbol or behaviour claim against the installed source; a hardware claim against the ISA \
documentation or the code the compiler emits. What you cannot check, leave out.
{numbers}
{citations}
6. A dead end counts when the reason it failed is general: what the campaign tried that sat within noise or hurt.
{placement}

Keep the patch small enough for a maintainer to review. Each edit states one claim in one or two lines, as a row or \
bullet in a list or table the card already has wherever one fits; {detail} Where the skill says the same wrong thing \
in several places, correct each place with the smallest change and add no explanation. Few well-checked edits beat \
many.

End with a section headed `{REPORT_HEADING}`: one line per edit (addition or correction; the card; the claim in under \
twenty words; its evidence as artifact paths and numbers, or source file and line), then one line per candidate you \
rejected, with the reason."""


def _skill_prefix(skill_dir: Path) -> str:
    """The skill's path inside its repository, so the patch applies from that repository's root."""
    root = run_git(skill_dir, "rev-parse", "--show-toplevel")
    if root.returncode != 0:
        return ""
    return f"{skill_dir.resolve().relative_to(Path(root.stdout.strip()).resolve()).as_posix()}/"


def _campaign_refs(workspace: Path) -> tuple[str, str, str]:
    base = Campaign(workspace).load().get("base_commit", "")
    if not base:
        raise DistillError(f"{workspace} holds no forge-loop campaign")
    head = run_git(workspace, "rev-parse", "HEAD").stdout.strip()
    record = workspace / "forge_experiments" / FINALIZE_JSON
    delivered = json.loads(record.read_text()).get("final_commit", "") if record.is_file() else ""
    history = (
        HISTORY_BRANCH
        if run_git(workspace, "rev-parse", "--verify", HISTORY_BRANCH).returncode == 0
        else head
    )
    return base, delivered or head, history


def _fresh_copy(skill_dir: Path, copy: Path) -> None:
    if copy.exists():
        shutil.rmtree(copy)
    shutil.copytree(skill_dir, copy, ignore=shutil.ignore_patterns("__pycache__"))
    run_git(copy, "init", "-q")
    (copy / ".git" / "info").mkdir(parents=True, exist_ok=True)
    (copy / ".git" / "info" / "exclude").write_text("__pycache__/\n*.pyc\n")
    run_git(copy, "add", "-A")
    run_git(copy, "-c", "user.name=distill", "-c", "user.email=distill@local", "commit", "-qm", "skill")


def _lint_patch(skill_dir: Path, copy: Path, commands: tuple[str, ...], repo: str) -> dict[str, dict]:
    """Each lint command that fails on the files the patch adds or changes; ``{repo}`` stands for the skill's
    repository root, which the copy is not in."""
    changed = tuple(
        path
        for path in run_git(copy, "diff", "--cached", "--name-only", "--diff-filter=AM").stdout.splitlines()
        if path
    )
    if not commands or not changed:
        return {}
    filled = tuple(command.replace("{repo}", repo) for command in commands)
    after = lint_failures(copy, filled, changed)
    existed = tuple(path for path in changed if (skill_dir / path).is_file())
    before = lint_failures(skill_dir, tuple(after), existed) if after and existed else {}
    return {
        command: {"output": output, "already_failing": command in before} for command, output in after.items()
    }


async def distill_campaign(
    workspace: str | Path,
    *,
    skill_dir: str | Path,
    out: str | Path,
    runtime: AgentRuntime,
    references: tuple[str, ...] = (),
    guides: tuple[str, ...] = (),
    lint_commands: tuple[str, ...] = (),
) -> dict:
    workspace, skill_dir, out = Path(workspace).resolve(), Path(skill_dir).resolve(), Path(out).resolve()
    if not (skill_dir / "SKILL.md").is_file():
        raise DistillError(f"{skill_dir} holds no SKILL.md")
    for guide in guides:
        if not (skill_dir / guide).is_file():
            raise DistillError(f"{guide} is not a file of {skill_dir}")
    base, delivered, history = _campaign_refs(workspace)
    copy = out / "skill"
    if copy == skill_dir or copy.is_relative_to(skill_dir) or skill_dir.is_relative_to(copy):
        raise DistillError(
            f"--out {out} would put the copy {copy} on or inside the skill {skill_dir}, or the skill inside it"
        )
    _fresh_copy(skill_dir, copy)
    resolved = tuple(str(Path(reference).resolve()) for reference in references)
    prompt = distill_prompt(
        copy=str(copy),
        workspace=str(workspace),
        base=base,
        delivered=delivered,
        history=history,
        references=resolved,
        guides=tuple(str(copy / guide) for guide in guides),
    )
    reply = await run_session(
        runtime, system=_ROLE, prompt=prompt, cwd=copy, add_dirs=[str(workspace), *resolved]
    )
    run_git(copy, "add", "-A")
    prefix = _skill_prefix(skill_dir)
    patch = run_git(copy, "diff", "--cached", f"--src-prefix=a/{prefix}", f"--dst-prefix=b/{prefix}").stdout
    files = [path for path in run_git(copy, "diff", "--cached", "--name-only").stdout.splitlines() if path]
    repo = run_git(skill_dir, "rev-parse", "--show-toplevel").stdout.strip() or str(skill_dir)
    lint = _lint_patch(skill_dir, copy, lint_commands, repo)
    report = report_of(reply, REPORT_HEADING) if reply is not None else ""
    write_report(out / PATCH_NAME, patch)
    write_report(out / REPORT_NAME, render_distill_md(skill_dir, report, patch, lint_commands, lint))
    result = {
        "skill_dir": str(skill_dir),
        "patch": str(out / PATCH_NAME),
        "report": str(out / REPORT_NAME),
        "files": files,
        "lint": lint,
        "failed": reply is None,
        "apply_from": repo,
    }
    write_report(out / RESULT_NAME, json.dumps(result, indent=2) + "\n")
    return result


def _lint_md(commands: tuple[str, ...], lint: dict[str, dict]) -> str:
    if not commands:
        return ""
    if not lint:
        return "\n\n## Lint\n\nThe files the patch adds or changes pass every lint command."
    parts = ["\n\n## Lint"]
    for command, failure in lint.items():
        before = " It already failed on those files in the skill." if failure["already_failing"] else ""
        parts.append(
            f"`{command}` fails on the files the patch adds or changes.{before}\n\n```text\n{failure['output']}\n```"
        )
    return "\n\n".join(parts)


def render_distill_md(
    skill_dir: Path, report: str, patch: str, lint_commands: tuple[str, ...], lint: dict[str, dict]
) -> str:
    diff = f"```diff\n{patch.rstrip()}\n```" if patch.strip() else "No edit proposed."
    return (
        f"# Proposed skill patch\n\nFor {skill_dir}; not applied.\n\n{report or '(no report)'}"
        f"{_lint_md(lint_commands, lint)}\n\n## Patch\n\n{diff}\n"
    )
