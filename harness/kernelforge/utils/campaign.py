# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What a campaign keeps on disk, in ``<workspace>/forge_experiments/``, where AKLR's tools read it: ``run.json``,
``events.jsonl``, ``lessons/iter_NNN.md``, ``dashboard.json`` and ``dashboard.html``, ``inbox/``, ``run_state.json``
(why the loop ended, as the shepherd reads it), and this engine's own state in ``kernelforge/``."""

from __future__ import annotations

import fcntl
import html
import json
import os
import re
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from kernelforge.utils.timing import load_anchor

EXPERIMENTS = "forge_experiments"
SPEND_KEYS = ("total_cost_usd", "input_tokens", "output_tokens", "calls")
CLEAR = "/clear"
# Guidance rides in every round's prompt; past this many characters the oldest messages drop out.
GUIDANCE_CHAR_LIMIT = 4000


class CampaignLockError(RuntimeError):
    """Another forge command holds the workspace."""


def read_json(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _json_lines(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except ValueError:
            continue
    return [record for record in records if isinstance(record, dict)]


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    staging.write_text(text, encoding="utf-8")
    os.replace(staging, path)


def write_report(path: Path, text: str) -> None:
    """``write_atomic`` for a report people read (finalize, ablation, distill, dashboard): readable by every user, as
    Hyperloom's KernelForge did (23bbaa09), whatever the process's umask."""
    write_atomic(path, text)
    os.chmod(path, 0o644)


# A relative path with a folder in it, not the tail of a longer path.
_RELATIVE_FILE = re.compile(r"(?<![\w./+-])[\w.+-]+(?:/[\w.+-]+)+\.\w+")


def _inside(root: Path, path: str) -> str:
    """``path``, relative, as a file of the skill at ``root`` (from inside its folder, or from its repository as
    ``.../<skill folder>/<path>``); empty when it names none."""
    marker = f"{root.name}/"
    for candidate in (path, path.rsplit(marker, 1)[1] if marker in path else ""):
        if candidate and (root / candidate).is_file() and (root / candidate).resolve().is_relative_to(root):
            return candidate
    return ""


# The lines a lesson tags for the book's maintenance tools, bare, as a bullet or in a code span; what the round did
# comes before them.
_LESSON_TAGS = re.compile(r"^\s*[-*]?\s*`?(Book|KB|NEGATIVES|HELD-FIXED|DISPROOF):", re.MULTILINE)


def lesson_summary(text: str) -> str:
    """What a round's lesson says it did, on one line: its text before the first tagged line."""
    return " ".join(_LESSON_TAGS.split(text, maxsplit=1)[0].split())


def skill_reads(reads: list[str], skill_dirs: list[str]) -> list[str]:
    """The files of the given skills that a round's tool calls named (``reads``: paths, Bash commands), as
    ``<skill folder>/<path inside it>``: an absolute path inside a skill, or a relative path with a folder in it that
    is a file of a skill, as an agent reads from inside the skill's folder or from its repository. A file of nested
    skills (the book and its folder for the language) is the innermost one's."""
    roots = sorted(
        {Path(skill).resolve() for skill in skill_dirs}, key=lambda root: len(root.parts), reverse=True
    )
    named: set[Path] = set()
    for text in reads:
        for root in roots:
            for match in re.finditer(re.escape(str(root)) + r"/([\w./+-]*\w\.\w+)", text):
                named.add(root / match.group(1))
            for match in _RELATIVE_FILE.finditer(text):
                inside = _inside(root, match.group(0))
                if inside:
                    named.add(root / inside)
    found = set()
    for path in named:
        root = next(root for root in roots if path.is_relative_to(root))
        found.add(f"{root.name}/{path.relative_to(root).as_posix()}")
    return sorted(found)


# forge-loop's stop reasons as the run state's (session_status, termination_reason): the values the shepherd's
# harness/automations/shepherd/scripts/campaign/pod/result.py reads. Any other reason is a failed session.
RUN_STATE_ENDINGS = {
    "stopped": ("paused", "force_stop"),
    "max_rounds": ("paused", "round_cap_reached"),
    "budget_exhausted": ("paused", "budget_exhausted"),
    "plateaued": ("completed", "directions_exhausted"),
    "gate_met": ("completed", "gate_met"),
}


class Campaign:
    """The files of the campaign in one workspace."""

    def __init__(self, workspace: str | Path):
        self.workspace = Path(workspace).resolve()
        self.root = self.workspace / EXPERIMENTS
        self.state = self.root / "kernelforge"
        self.run_json = self.root / "run.json"
        self.events = self.root / "events.jsonl"
        self.lessons = self.root / "lessons"
        self.inbox = self.root / "inbox"
        self.rounds_file = self.state / "rounds.jsonl"
        self.bench_file = self.state / "bench.jsonl"
        self.anchor_file = self.state / "anchor.json"
        self.noise_floor_file = self.state / "noise_floor.json"
        self.run_state = self.root / "run_state.json"

    @contextmanager
    def lock(self) -> Iterator[None]:
        """Hold the workspace for one forge command; another one running on it raises ``CampaignLockError``."""
        self.state.mkdir(parents=True, exist_ok=True)
        with (self.state / ".lock").open("w") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise CampaignLockError(f"another forge command holds {self.workspace}") from error
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def load(self) -> dict:
        return read_json(self.run_json)

    def save(self, record: dict) -> None:
        write_atomic(self.run_json, json.dumps(record, indent=2) + "\n")

    def event(self, kind: str, **fields) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with self.events.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"type": kind, "time": time.time(), **fields}) + "\n")

    def rounds(self) -> list[dict]:
        return _json_lines(self.rounds_file)

    def write_run_state(self, reason: str | None) -> None:
        """The session as running (``reason`` None), or ended for ``reason``: a loop that dies reads as running."""
        status, ending = (
            ("running", None) if reason is None else RUN_STATE_ENDINGS.get(reason, ("failed", reason))
        )
        state = {
            "session_status": status,
            "termination_reason": ending,
            "reason": reason,
            "iteration": len(self.rounds()),
        }
        write_atomic(self.run_state, json.dumps(state, indent=2) + "\n")

    def add_round(self, entry: dict) -> None:
        self.state.mkdir(parents=True, exist_ok=True)
        with self.rounds_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")

    def benches(self) -> list[dict]:
        return _json_lines(self.bench_file)

    def recent_skill_reads(self, rounds: int = 5) -> list[tuple[int, list[str]]]:
        """Each of the last ``rounds`` rounds' skill reads, as its number and the files, oldest first."""
        events = [event for event in _json_lines(self.events) if event.get("type") == "iteration_result"]
        return [(event.get("iter"), event.get("skill_reads") or []) for event in events[-rounds:]]

    def note_spend(self, totals: dict) -> None:
        """This session's LLM spend so far, on its entry in ``run.json``; the dashboard adds up the sessions."""
        record = self.load()
        spend = {key: totals.get(key, 0) for key in SPEND_KEYS}
        record["sessions"][-1]["spend"] = spend | {"priced": totals.get("cost_available", True)}
        self.save(record)

    def cases(self, commit: str) -> list[dict]:
        """Each scored workload's time for ``commit``, from its last benchmark as the candidate, beside the anchor's."""
        if not self.anchor_file.is_file():
            return []
        measured = next(
            (
                record["case_ms"]
                for record in reversed(self.benches())
                if record.get("head") == commit and not record.get("timed") and record.get("case_ms")
            ),
            {},
        )
        return [
            {
                "case": case,
                "anchor_ms": ms,
                "ms": measured.get(case),
                "speedup": ms / measured[case] if measured.get(case) else None,
            }
            for case, ms in sorted(load_anchor(self.anchor_file)[1].items())
        ]

    def speedup_of(self, commit: str, *, since: float = 0.0) -> float | None:
        """The last score measured for ``commit``, as the candidate of a benchmark run after ``since``."""
        for record in reversed(self.benches()):
            if record.get("time", 0.0) < since:
                break
            if record.get("head") == commit and not record.get("timed") and record.get("speedup"):
                return float(record["speedup"])
        return None

    def best(self) -> dict:
        """The kept round the campaign stands on, or its start."""
        kept = [entry for entry in self.rounds() if entry.get("kept") and entry.get("commit")]
        if kept:
            return kept[-1]
        record = self.load()
        return {
            "iter": 0,
            "commit": record.get("base_commit", ""),
            "mean_case_speedup": record.get("start_speedup"),
        }

    def lesson_path(self, iteration: int) -> Path:
        return self.lessons / f"iter_{iteration:03d}.md"

    def record_round(self, number: int, result, reads: list[str], *, active_seconds: float) -> dict:
        """One round in ``rounds.jsonl``, ``events.jsonl``, its lesson and the dashboard."""
        record = self.load()
        if record.get("start_speedup") is None:
            record["start_speedup"] = self.speedup_of(record["base_commit"])
            self.save(record)
        speedup = self.speedup_of(result.commit_hash) if result.commit_hash else None
        reason = "" if result.kept else (result.revert_reason or result.validation_summary or "")[-300:]
        lesson = self.lesson_path(number)
        written = lesson.read_text(encoding="utf-8") if lesson.is_file() else ""
        entry = {
            "iter": number,
            # The round's own lesson record tells what it did; the opening of the agent's reply stands in without one.
            "account": (lesson_summary(written) or result.agent_rationale or "")[:300],
            "kept": bool(result.kept),
            "wall_ms": result.wall_ms,
            "active_seconds": active_seconds,
            "mean_case_speedup": speedup,
            "revert_reason": reason,
            "commit": result.commit_hash,
            "status": result.admission_status,
            "time": time.time(),
        }
        self.add_round(entry)
        self.event(
            "iteration_result",
            **{
                key: entry[key]
                for key in ("iter", "kept", "commit", "wall_ms", "mean_case_speedup", "revert_reason")
            },
            status=entry["status"],
            skill_reads=skill_reads(reads, record.get("skill_dirs") or []),
        )
        lesson.parent.mkdir(parents=True, exist_ok=True)
        text = written or f"(no agent summary)\n\n{entry['account']}\n"
        verdict = "kept" if entry["kept"] else f"not kept: {reason or entry['status']}"
        score = f"{speedup:.4f}x" if speedup else "not measured"
        lesson.write_text(
            f"{text.rstrip()}\n\n---\nMeasured by the loop: {verdict}; score {score}.\n", encoding="utf-8"
        )
        self.publish_dashboard()
        return entry

    def publish_dashboard(self) -> Path:
        record = self.load()
        rounds = self.rounds()
        best = self.best()
        inbox = OperatorInbox(self.workspace)
        state, sessions = read_json(self.run_state), record.get("sessions") or [{}]
        spent = [session.get("spend") or {} for session in sessions]
        payload = {
            "status": {
                "session": state.get("session_status"),
                "reason": state.get("reason"),
                "ends_by": sessions[-1].get("started", 0) + sessions[-1].get("max_hours", 0) * 3600,
            },
            "spend": {key: sum(entry.get(key, 0) for entry in spent) for key in SPEND_KEYS}
            | {"priced": all(entry.get("priced", True) for entry in spent)},
            "cases": self.cases(best.get("commit") or ""),
            "kernel": record.get("kernel"),
            "kernel_backend": record.get("kernel_backend"),
            "engine": "kernelforge",
            "anchor": record.get("anchor") or {},
            "start": {"commit": record.get("base_commit"), "mean_case_speedup": record.get("start_speedup")},
            "best": best,
            "rounds": rounds,
            "directions": {"ledger": []},
            "operator": {"waiting": inbox.waiting(), "standing": list(inbox.active_guidance())},
            "updated": time.time(),
        }
        write_report(self.root / "dashboard.json", json.dumps(payload, indent=2) + "\n")
        write_report(self.root / "dashboard.html", _dashboard_html(payload))
        return self.root / "dashboard.html"


def _speedup(value) -> str:
    return f"{value:.4f}x" if isinstance(value, (int, float)) else "-"


def _dashboard_html(payload: dict) -> str:
    anchor = payload["anchor"]
    bar = anchor.get("serving_speedup")
    rows = "\n".join(
        "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            entry.get("iter"),
            "kept" if entry.get("kept") else "reverted",
            _speedup(entry.get("mean_case_speedup")),
            html.escape(str(entry.get("commit") or "")[:12]),
            html.escape(str(entry.get("revert_reason") or "")),
            html.escape(str(entry.get("account") or "")),
        )
        for entry in reversed(payload["rounds"])
    )
    operator = payload.get("operator") or {}
    said = [
        f"<li>waiting for the next round: {html.escape(text)}</li>" for text in operator.get("waiting", [])
    ]
    said += [f"<li>{html.escape(text)}</li>" for text in operator.get("standing", [])]
    messages = (
        "<h2>Operator messages</h2><p>Standing guidance, newest first; withdraw it with "
        f"<code>forge-say --clear</code>.</p><ul>{''.join(said)}</ul>"
        if said
        else ""
    )
    status = payload.get("status") or {}
    running = status.get("session") == "running"
    ends = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(status.get("ends_by") or 0))
    spend = payload.get("spend") or {}
    dollars = f"${spend.get('total_cost_usd', 0):.2f}, " if spend.get("priced", True) else ""
    cases = "\n".join(
        "<tr><td>{}</td><td>{:.4f}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            html.escape(str(entry["case"])),
            entry["anchor_ms"],
            f"{entry['ms']:.4f}" if entry.get("ms") else "-",
            _speedup(entry.get("speedup")),
            ("met" if entry["speedup"] >= bar else "below")
            if isinstance(bar, (int, float)) and entry.get("speedup")
            else "-",
        )
        for entry in payload.get("cases") or []
    )
    title = html.escape(str(payload.get("kernel") or "forge-loop"))
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><meta http-equiv="refresh" content="60"><title>{title}</title>
<style>body{{font-family:sans-serif;margin:2em}}td,th{{border:1px solid #ccc;padding:4px 8px;text-align:left}}
table{{border-collapse:collapse}}</style></head><body>
<h1>{title}</h1>
<p>Status: {html.escape(str(status.get("session") or "not started"))}{f", ends by {ends}" if running else ""}\
{f" ({html.escape(str(status['reason']))})" if status.get("reason") else ""}. LLM spend: {dollars}{spend.get("calls", 0)} \
calls, {spend.get("input_tokens", 0):,} input and {spend.get("output_tokens", 0):,} output tokens.</p>
<p>Score: mean over the workloads of {html.escape(str(anchor.get("label") or "the anchor"))}'s time over the kernel's.
{f"Serving bar: {bar:.2f}x." if isinstance(bar, (int, float)) else ""}</p>
<p>Start: {_speedup(payload["start"].get("mean_case_speedup"))}. Best: {_speedup(payload["best"].get("mean_case_speedup"))}
(round {payload["best"].get("iter")}, {html.escape(str(payload["best"].get("commit") or "")[:12])}).</p>
{messages}
<h2>The best kernel by workload</h2>
<table><tr><th>workload</th><th>anchor ms</th><th>best ms</th><th>speedup</th><th>serving bar</th></tr>
{cases}
</table>
<h2>Rounds</h2>
<table><tr><th>round</th><th>verdict</th><th>score</th><th>commit</th><th>why</th><th>account</th></tr>
{rows}
</table></body></html>
"""


# Operator messages: one file per message in inbox/, archived under inbox/archive/ when a round reads it.


@dataclass(frozen=True)
class OperatorMessage:
    name: str
    text: str


def post_message(workspace: str | Path, text: str) -> Path:
    """Write one message in a single rename, so the loop never reads half of it; return its path."""
    folder = Campaign(workspace).inbox
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{time.time_ns():020d}-{os.getpid()}-{uuid.uuid4().hex[:6]}.md"
    staging = folder / f".{name}.tmp"
    staging.write_text(text.strip() + "\n", encoding="utf-8")
    os.replace(staging, folder / name)
    return folder / name


def _posted_name(archived: Path) -> str:
    return archived.name.split("-", 1)[1] if archived.name.startswith("iter_") else archived.name


class OperatorInbox:
    def __init__(self, workspace: str | Path) -> None:
        self.folder = Campaign(workspace).inbox
        self.archive = self.folder / "archive"

    def pending(self) -> list[Path]:
        if not self.folder.is_dir():
            return []
        return sorted(
            path
            for path in self.folder.iterdir()
            if path.is_file() and path.suffix == ".md" and path.name[0] != "."
        )

    def waiting(self) -> list[str]:
        """The messages no round has read yet, oldest first."""
        return [path.read_text(encoding="utf-8", errors="replace").strip() for path in self.pending()]

    def consume(self, iteration: int) -> list[OperatorMessage]:
        """Move every pending message to the archive under this round; return them."""
        messages = []
        for path in self.pending():
            text = path.read_text(encoding="utf-8", errors="replace").strip()
            self.archive.mkdir(parents=True, exist_ok=True)
            os.replace(path, self.archive / f"iter_{iteration:03d}-{path.name}")
            messages.append(OperatorMessage(name=path.name, text=text))
        return messages

    def active_guidance(self) -> tuple[str, ...]:
        """Messages archived since the last ``/clear``, newest first, within ``GUIDANCE_CHAR_LIMIT``."""
        if not self.archive.is_dir():
            return ()
        texts = [
            path.read_text(encoding="utf-8", errors="replace").strip()
            for path in sorted(self.archive.glob("iter_*.md"), key=_posted_name)
        ]
        cleared = max((index for index, text in enumerate(texts) if text == CLEAR), default=-1)
        guidance, used = [], 0
        for text in reversed(texts[cleared + 1 :]):
            if used + len(text) > GUIDANCE_CHAR_LIMIT:
                break
            guidance.append(text)
            used += len(text)
        return tuple(guidance)
