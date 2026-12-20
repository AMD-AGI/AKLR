# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""forge-finalize: deliver a finished campaign as one reviewed commit.

An agent reviews the kept change as a whole; the kernel it leaves is checked by AKLR and timed in pairs beside the
campaign's best, and a review that breaks or slows the kernel is discarded. The rounds are then squashed into one
commit on the campaign's base; the per-round history stays on ``forge-history``.
"""

from __future__ import annotations

import ast
import json
import random
import re
import shlex
import shutil
import statistics
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from kernelforge.utils.ablation import MIN_FLOOR, load_ablation, pricing_text
from kernelforge.utils.agent_session import AgentRuntime, run_session
from kernelforge.utils.campaign import Campaign, read_json, write_report
from kernelforge.utils.style_gate import MAX_COMMENT_SHARE, style_findings
from kernelforge.utils.timing import (
    MAX_PAIRS,
    MIN_MARGIN,
    TimingError,
    bounds,
    checkout_tree,
    git,
    measure_pairs,
    run_driver,
    run_git,
    tree_of,
)

FINALIZE_JSON, FINALIZE_MD = "finalize.json", "finalize.md"
HISTORY_BRANCH = "forge-history"
REPORT_HEADING = "## Review report"
_LINT_TAIL = 1500
_IDENTITY = re.compile(r"\s*(.+?)\s*<([^<>\s]+)>\s*")

_ROLE = (
    "You review the kernel a finished GPU-kernel optimization campaign delivers, as one change, before its kept "
    "commits are squashed into one. You remove what does not pay for itself and bring the rest to the delivery "
    "rules, without changing what the kernel computes. You edit only the files you are given."
)

DELIVERY_RULES = """Delivery rules (a reviewer rejects the change if any one is broken):
1. Concise. No dead code: no unused variable, function, import, branch, constant or knob; no disabled experiment
   arm, alternative path kept for later, commented-out code or probe. In traced kernel code (FlyDSL, Triton) a name
   only the traced body reads is used: search the file before deleting an "unused" name, and run the driver after.
2. Reuse. No private copy of a helper the kernel's library or repository already has.
3. Comments. English; why, not what; at most 3 lines per block, docstrings included; at most {share:.0%} of the lines
   the change adds; no measured numbers, dates, iteration numbers or change logs (they go in your report, which
   becomes the commit message).
4. No debug traces: no print, debug or tmp names, TODO without an issue, breakpoint.
5. Names follow the file's existing style; no magic number where the value derives from the shape or a named
   constant.
6. The lint commands below pass on the files you edit.""".format(share=MAX_COMMENT_SHARE)


class FinalizeError(RuntimeError):
    """The campaign cannot be delivered as it stands."""


@dataclass(frozen=True)
class DeliveryOptions:
    author: str = ""
    lint_commands: tuple[str, ...] = ()
    guides: tuple[str, ...] = ()
    review_rounds: int = 2
    pairs: int = 3
    timeout_sec: int = 900


def _paths(output: str) -> list[str]:
    return [path for path in output.split("\0") if path]


def code_of(source: str) -> str | None:
    """The source's syntax tree without docstrings, comments or layout; None when it does not parse."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        documented = isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        if documented and node.body and isinstance(node.body[0], ast.Expr):
            value = node.body[0].value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                node.body = node.body[1:] or [ast.Pass()]
    return ast.dump(tree)


def lint_failures(cwd: Path, commands: tuple[str, ...], files: tuple[str, ...]) -> dict[str, str]:
    """Each lint command that fails on ``files`` in ``cwd``, with the end of what it said."""
    failures = {}
    for command in commands:
        try:
            ran = subprocess.run([*shlex.split(command), *files], cwd=cwd, capture_output=True, text=True)
        except OSError as error:
            failures[command] = f"could not run: {error}"
            continue
        if ran.returncode != 0:
            failures[command] = (ran.stdout + ran.stderr).strip()[-_LINT_TAIL:]
    return failures


def report_of(reply: str, marker: str = REPORT_HEADING) -> str:
    """What an agent's reply says after its ``marker`` heading, or all of it when it has none."""
    _, heading, report = (reply or "").partition(marker)
    return (report if heading else reply or "").strip()


def review_prompt(
    *,
    base: str,
    best: str,
    kept: int,
    files: tuple[str, ...],
    driver: str,
    pricing: str,
    options: DeliveryOptions,
    findings: tuple[str, ...],
    number: int,
) -> str:
    listed = " ".join(files)
    lint = "\n".join(f"- `{command} {listed}`" for command in options.lint_commands) or "- none given"
    guides = (
        "\n\nThe kernel's repository has its own rules for this language; read them first and apply them to the "
        "code the campaign added:\n" + "\n".join(f"- {path}" for path in options.guides)
        if options.guides
        else ""
    )
    open_findings = (
        "\n\nThe previous round left these findings; fix them:\n"
        + "\n".join(f"- {line}" for line in findings)
        if findings
        else ""
    )
    return f"""Review round {number}. The campaign started from {base} and kept {kept} commit(s); HEAD ({best}) is \
its best kernel. You may edit only: {listed}. Never edit the driver ({driver}), program.md or any other file, run no \
git command that changes the index or history, and run no command that deletes anything outside the workspace.

1. Read the whole delivered change: `git diff {base} HEAD -- {listed}`. Where a part's purpose is unclear, \
`git log --reverse -p {base}..HEAD -- {listed}` shows the round that added it.
2. Tell the main changes from the passengers.
{pricing}
   Code that a round within noise or hurting added, and that no paying round needs, is removed. A paying change \
stays whatever its size; one with many lines for its gain may be simplified only where its speed is kept.
3. Bring what remains to the delivery rules.
4. Keep what the kernel computes: run `python {driver}` to check it with AKLR after your edits. When you are done the \
kernel is checked again and timed beside HEAD; your edits are discarded if it is wrong or slower.

{DELIVERY_RULES}{guides}

Lint commands:
{lint}{open_findings}

End with a section headed `{REPORT_HEADING}`: one line per edit you made and why, then one line naming the rules \
you checked and found nothing to fix."""


class _Delivery:
    def __init__(self, campaign: Campaign, runtime: AgentRuntime, options: DeliveryOptions):
        self.campaign, self.runtime, self.options = campaign, runtime, options
        self.workspace = campaign.workspace
        self.record = campaign.load()
        if not self.record:
            raise FinalizeError(f"{self.workspace} holds no forge-loop campaign")
        kept = [entry for entry in campaign.rounds() if entry.get("kept") and entry.get("commit")]
        if not kept:
            raise FinalizeError("the campaign kept no change to deliver")
        self.kept, self.best_kept = kept, kept[-1]["commit"]
        self.base = self.record["base_commit"]
        self.head = git(self.workspace, "rev-parse", "HEAD")
        if tree_of(self.workspace, self.head) != tree_of(self.workspace, self.best_kept):
            delivered = read_json(campaign.root / FINALIZE_JSON).get("final_commit") == self.head
            raise FinalizeError(
                f"already delivered as {self.head[:12]}"
                if delivered
                else f"the workspace is at {self.head[:12]}, not at the campaign's best {self.best_kept[:12]}"
            )
        if git(self.workspace, "status", "--porcelain", "--untracked-files=no"):
            raise FinalizeError("the workspace has uncommitted changes")
        self.driver = self.record["driver"]
        self.files = tuple(self.record["source_files"])
        self.ablation = load_ablation(campaign.root, self.best_kept)
        # The campaign's own A-vs-A noise when its candidates were timed in pairs, else the ablation's.
        measured = read_json(campaign.state / "noise_floor.json").get("floor")
        self.floor = (
            max(float(measured), MIN_MARGIN)
            if measured is not None
            else float(self.ablation.get("noise_floor") or MIN_FLOOR)
        )
        self.report: dict = {
            "base": self.base,
            "best": self.head,
            "files": list(self.files),
            "floor": self.floor,
        }

    def _save(self) -> None:
        write_report(self.campaign.root / FINALIZE_JSON, json.dumps(self.report, indent=2) + "\n")
        write_report(self.campaign.root / FINALIZE_MD, render_finalize_md(self.report))

    def _changed(self) -> list[str]:
        tracked = _paths(git(self.workspace, "diff", "-z", "--name-only", "HEAD", strip=False))
        untracked = _paths(
            git(self.workspace, "ls-files", "-z", "--others", "--exclude-standard", strip=False)
        )
        return [*tracked, *untracked]

    def _restore(self, paths: list[str]) -> None:
        tracked = set(_paths(git(self.workspace, "ls-files", "-z", strip=False)))
        if any(path in tracked for path in paths):
            git(self.workspace, "checkout", "HEAD", "--", *(path for path in paths if path in tracked))
        for path in paths:
            if path not in tracked:
                (self.workspace / path).unlink(missing_ok=True)

    def _findings(self) -> dict[str, str]:
        failing = lint_failures(self.workspace, self.options.lint_commands, self.files)
        return {command: output for command, output in failing.items() if command not in self.lint_at_base}

    def _style(self) -> list[str]:
        return style_findings(self.workspace, self.base, self.files)

    async def _review(self) -> None:
        style, lint = self._style(), self._findings()
        self.report["before_review"] = {"style": style, "lint": lint, "lint_at_base": self.lint_at_base}
        rounds, findings = [], (*style, *(f"`{c}` fails: {o}" for c, o in lint.items()))
        for number in range(1, self.options.review_rounds + 1):
            prompt = review_prompt(
                base=self.base,
                best=self.head,
                kept=len(self.kept),
                files=self.files,
                driver=self.driver,
                pricing=pricing_text(self.ablation),
                options=self.options,
                findings=findings,
                number=number,
            )
            reply = await run_session(
                self.runtime,
                system=_ROLE,
                prompt=prompt,
                cwd=self.workspace,
                add_dirs=sorted({str(Path(guide).parent) for guide in self.options.guides}),
            )
            outcome = "## Failed\n" if reply is None else f"## Reply\n\n{reply}\n"
            write_report(
                self.campaign.root / "finalize" / f"review_{number}.md",
                f"# Delivery review, round {number}\n\n## Task\n\n{prompt}\n\n{outcome}",
            )
            stray = [path for path in self._changed() if path not in self.files]
            self._restore(stray)
            style, lint = self._style(), self._findings()
            rounds.append(
                {
                    "round": number,
                    "failed": reply is None,
                    "report": report_of(reply) if reply is not None else "",
                    "stray": stray,
                    "style": style,
                    "lint": lint,
                }
            )
            findings = (*style, *(f"`{c}` fails: {o}" for c, o in lint.items()))
            if reply is None or not findings:
                break
        self.report["review"] = {"rounds": rounds, "changed": self._changed()}
        self._save()

    def _only_words_changed(self, changed: list[str]) -> bool:
        for path in changed:
            shown = run_git(self.workspace, "show", f"HEAD:{path}")
            file = self.workspace / path
            if not path.endswith(".py") or shown.returncode != 0 or not file.is_file():
                return False
            before = code_of(shown.stdout)
            if before is None or before != code_of(file.read_text(encoding="utf-8")):
                return False
        return True

    def _correct(self) -> tuple[bool, str]:
        completed = run_driver(self.workspace / self.driver, [], timeout=self.options.timeout_sec)
        verdict = re.search(r"^allclose: (True|False)$", completed.stdout, re.MULTILINE)
        passed = completed.returncode == 0 and verdict is not None and verdict.group(1) == "True"
        findings = [line for line in completed.stdout.splitlines() if line.startswith("aklr_findings:")]
        summary = "AKLR passes every workload" if passed else "\n".join(findings) or completed.stderr[-1000:]
        return passed, summary

    def _time(self) -> dict:
        """The reviewed kernel timed beside the best in pairs, more while the lower bound of best time over reviewed
        time sits under 1 - floor: slower only when the upper bound does too."""
        margin = 1.0 - self.floor
        try:
            best = checkout_tree(self.workspace, self.head, self.campaign.state / "trees") / self.driver
            _, _, scores = measure_pairs(
                self.workspace / self.driver,
                best,
                pairs=self.options.pairs,
                more=lambda scores: bounds(scores)[0] < margin,
                rng=random.Random(f"{self.head}:review"),
                names=("the reviewed kernel", "the best kernel"),
                warmup=10,
                iters=30,
                deadline=time.monotonic()
                + self.options.timeout_sec * 2 * max(self.options.pairs, MAX_PAIRS),
                timeout=self.options.timeout_sec,
            )
        except (TimingError, ValueError) as error:
            return {"pairs": self.options.pairs, "failure": str(error)[-500:], "slower": None}
        lower, upper = bounds(scores)
        return {
            "pairs": len(scores),
            "ratio": statistics.fmean(scores),
            "lower": lower,
            "upper": upper,
            "floor": self.floor,
            "slower": upper < margin,
        }

    def _gate(self) -> None:
        changed = self.report["review"]["changed"]
        if not changed:
            self.report["gates"] = {"kept": False, "reason": "the review changed nothing"}
            return
        if self._only_words_changed(changed):
            self.report["gates"] = {"kept": True, "reason": "", "same_code": True}
            return
        correct, summary = self._correct()
        gates: dict = {"correctness": summary, "correct": correct}
        if correct:
            gates["timing"] = self._time()
        timing = gates.get("timing") or {}
        reason = (
            "the reviewed kernel fails correctness"
            if not correct
            else f"the reviewed kernel could not be timed: {timing['failure']}"
            if timing.get("slower") is None
            else "the reviewed kernel is slower than the best"
            if timing["slower"]
            else ""
        )
        if reason:
            self._restore(changed)
        self.report["gates"] = gates | {"kept": not reason, "reason": reason}

    def _commit_args(self) -> list[str]:
        if not self.options.author:
            return []
        match = _IDENTITY.fullmatch(self.options.author)
        if match is None:
            raise FinalizeError(f"--author must read 'Name <email>', not {self.options.author!r}")
        name, email = match.groups()
        return ["-c", f"user.name={name}", "-c", f"user.email={email}"]

    def _message(self, paths: list[str]) -> str:
        start = self.record.get("start_speedup")
        best = self.campaign.best().get("mean_case_speedup")
        scores = f" ({start:.4f}x -> {best:.4f}x)" if start and best else ""
        lines = [
            f"forge-loop: deliver {self.record['kernel']}{scores}",
            "",
            pricing_text(self.ablation).strip(),
            "",
        ]
        gates = self.report["gates"]
        lines.append(f"Review: {'kept' if gates['kept'] else 'not kept: ' + gates['reason']}")
        if gates["kept"]:
            for entry in self.report["review"]["rounds"]:
                lines += [line for line in entry["report"].splitlines() if line.strip()]
        timing = gates.get("timing") or {}
        if "ratio" in timing:
            lines.append(
                f"Timed beside the best in {timing['pairs']} pairs: reviewed/best score {timing['ratio']:.4f} "
                f"[{timing['lower']:.4f}, {timing['upper']:.4f}], noise floor {timing['floor']:.2%}."
            )
        style = self.report["style_left"]
        lines.append(
            f"Style: {len(style)} finding(s) left, listed in finalize.md." if style else "Style: clean."
        )
        left = (self.report["review"]["rounds"] or [{}])[-1].get("lint") or {}
        lines += [f"Lint: {len(left)} command(s) failing." if left else "Lint: clean.", ""]
        lines.append(f"Files: {', '.join(paths)}. Per-round history: {HISTORY_BRANCH} ({self.head[:12]}).")
        return "\n".join(lines) + "\n"

    def _squash(self) -> None:
        workspace = self.workspace
        git(workspace, "branch", "-f", HISTORY_BRANCH, self.head)
        if self.report["gates"]["kept"]:
            git(workspace, "add", "-A", "--", *self.report["review"]["changed"])
        git(workspace, "reset", "-q", "--soft", self.base)
        paths = _paths(git(workspace, "diff", "-z", "--cached", "--name-only", self.base, strip=False))
        if not paths:
            git(workspace, "reset", "-q", "--soft", self.head)
            raise FinalizeError("the delivered kernel is the one the campaign started from")
        message = self._message(paths)
        git(workspace, *self._commit_args(), "commit", "-q", "-F", "-", stdin=message)
        final = git(workspace, "rev-parse", "HEAD")
        self.report |= {
            "final_commit": final,
            "history_branch": HISTORY_BRANCH,
            "paths": paths,
            "outside_sources": [path for path in paths if path not in self.files],
            "diff_stat": git(workspace, "diff", "--stat", self.base, final, strip=False),
            "message": message,
        }

    async def run(self) -> dict:
        self._commit_args()
        base_tree = checkout_tree(self.workspace, self.base, self.campaign.state / "trees")
        with tempfile.TemporaryDirectory(prefix="forge-lint-") as temporary:
            disposable = Path(temporary) / "tree"
            shutil.copytree(base_tree, disposable, symlinks=True)
            self.lint_at_base = lint_failures(disposable, self.options.lint_commands, self.files)
        await self._review()
        rounds = self.report["review"]["rounds"]
        if rounds and rounds[-1]["failed"]:
            self._abandon("the review session failed")
        self._gate()
        left = self._findings()
        if left:
            self.report["gates"]["lint_left"] = left
            self._abandon(f"the kernel to deliver still fails {', '.join(f'`{c}`' for c in left)}")
        self.report["style_left"] = self._style()
        self._save()
        self._squash()
        self._save()
        return self.report

    def _abandon(self, reason: str) -> None:
        """Undo the review's edits and stop before anything is delivered: forge-finalize can run again."""
        self._restore(self._changed())
        self.report["abandoned"] = reason
        self._save()
        raise FinalizeError(f"{reason}; nothing delivered, the workspace is back at {self.head[:12]}")


async def finalize_campaign(
    workspace: str | Path, *, runtime: AgentRuntime, options: DeliveryOptions
) -> dict:
    campaign = Campaign(workspace)
    with campaign.lock():
        report = await _Delivery(campaign, runtime, options).run()
        campaign.publish_dashboard()
        return report


def render_finalize_md(report: dict) -> str:
    gates = report.get("gates") or {}
    lines = [f"# Delivery of {str(report.get('best', ''))[:12]}", ""]
    if report.get("final_commit"):
        lines += [
            f"Final commit: `{report['final_commit'][:12]}`; per-round history on `{report.get('history_branch')}`.",
            "",
        ]
        if report.get("outside_sources"):
            lines += [
                f"Files outside the kernel's sources in the commit: {', '.join(report['outside_sources'])}",
                "",
            ]
    if report.get("abandoned"):
        lines += [f"Not delivered: {report['abandoned']}; the review's edits are undone.", ""]
    if report.get("style_left"):
        lines += [
            "Style findings in the delivered change:",
            *(f"- {item}" for item in report["style_left"]),
            "",
        ]
    if gates:
        lines += [f"Review {'kept' if gates.get('kept') else 'not kept: ' + str(gates.get('reason'))}.", ""]
    timing = gates.get("timing") or {}
    if "ratio" in timing:
        lines += [
            f"Timed beside the best in {timing['pairs']} pairs: reviewed/best score {timing['ratio']:.4f} "
            f"[{timing['lower']:.4f}, {timing['upper']:.4f}], noise floor {timing['floor']:.2%}.",
            "",
        ]
    for entry in (report.get("review") or {}).get("rounds", []):
        lines += [f"## Review round {entry['round']}{' (failed)' if entry.get('failed') else ''}", ""]
        lines += [entry.get("report") or "(no report)", ""]
        if entry.get("stray"):
            lines += [f"Edits outside the kernel's sources, undone: {', '.join(entry['stray'])}", ""]
        left = [*entry.get("style", []), *(f"{command} fails" for command in entry.get("lint", {}))]
        lines += [
            ("Left after this round:\n" + "\n".join(f"- {item}" for item in left))
            if left
            else "Style and lint: clean.",
            "",
        ]
    if report.get("diff_stat"):
        lines += ["```", report["diff_stat"].rstrip(), "```", ""]
    return "\n".join(lines)
