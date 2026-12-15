"""book_check.py <forge_experiments dir> <rounds already seen> [book root]: one line for each round that ended
after those, whether it used the kernel optimization book: `READ iter N: ...`, `MISSED iter N: ...` (the plan named
pages, none of them opened), `UNNAMED iter N: ...` (the plan named none, no page opened) or `SKIP iter N: ...` (no
implementer session ran: the round measured a queued candidate).

Each implementer session is judged against the plan it was given (`session_plan`: the optimization_plan.md or
lane_NNN.md its first message names or carries, else the round's plan), its lane by the same four verdicts; the
round's verdict is its result lane's (iteration_result's `lane_id`, a round of one implementer its session), or,
with none to tell, READ where a lane read and MISSED where none did. The line ends with every lane's verdict,
`lanes: 1 READ, 2 READ, 3 MISSED*` (`*` the result lane; `solo` a round of one implementer).

A round used the book when its implementer opened a page (`skill_reads` of its iteration_result, which counts the
implementer's session alone), or when its plan (candidates/index.jsonl, or for a round of one implementer orchestration/iter_NNN/optimization_plan.md) or its lesson (dashboard.json's account)
has a `KB: matched` or `KB: no-match` line: the planning agents' lookups are recorded there and nowhere else.

Each line also says what the book rule the loop is given asks of the implementer: the book pages the round's plan
names (on a `KB: matched` line or a line that says "read"), which of them the implementer opened (`missed`: named,
neither opened nor pasted under the plan's `## Book excerpts`), and the pages its lesson claims with `KB: matched`
that it did not open (`unopened claims`). With the book root, only names of pages the book has count. And whether
the plan pasted the named pages' passages under a `## Book excerpts` section, the book rule's earlier form (the
current one names pages only, under `## Book pages`, no text pasted), counted for plans of that form:
`excerpts k/n pages, L lines` (n: pages named outside that section), or `excerpts: none`.


Each line ends with `| rule: SKILL.md k/m, first message j/m`: of the round's m implementer sessions, how many
carried the book rule in their SKILL.md (book_prep.py puts it at the top) and how many in their first message (the
rule, or a forge-say post's pointer to it). With the book root only; without it, 0."""

import json
import re
import sys
from pathlib import Path

LOOKUP_RE = re.compile(
    r"(?:\*\*)?`?(?:Book|KB)(?:\*\*)?:(?:\*\*)?\s*`?(matched|no-match)\b[^\n]*", re.IGNORECASE
)
INSTRUCTION_RE = re.compile(r"\b(?:log the|record|write|unless|if (?:it|the|they)|would)\b", re.IGNORECASE)
PAGE_RE = re.compile(r"(?<![\w/.-])((?:[\w.-]+/)*[\w.-]+\.md)\b")
NAMING_RE = re.compile(r"KB:\*{0,2}\s*`?matched\b|\bread\b", re.IGNORECASE)
CLAIMING_RE = re.compile(r"KB:\*{0,2}\s*`?matched\b", re.IGNORECASE)
BOOK = "kernel-optimization-book/"
PAGES_RE = re.compile(r"^(#{1,6})\s*\**Book pages\b", re.IGNORECASE)
ANY_RE = re.compile(r".")
EXCERPTS_RE = re.compile(r"^(#{1,6})\s*\**Book excerpts\b", re.IGNORECASE)
HEADING_RE = re.compile(r"^(#{1,6})\s")


def lookups(text: str) -> list[str]:
    out = []
    for line in (text or "").splitlines():
        match = LOOKUP_RE.search(line)
        if match and not INSTRUCTION_RE.search(line[: match.start()]):
            out.append(match.group(0).strip()[:160])
    return out


def pages(naming: re.Pattern, text: str, book: Path | None) -> list[str]:
    """The pages named on the lines of ``text`` that ``naming`` matches; without the book, only paths in a folder."""
    found = []
    for line in (text or "").splitlines():
        if not naming.search(line):
            continue
        for match in PAGE_RE.finditer(line):
            page = match.group(1).removeprefix(BOOK)
            known = (book / page).is_file() if book is not None else "/" in page
            if known and page not in found:
                found.append(page)
    return found


def listed(text: str) -> str:
    """The plan's `## Book pages` section (the rule's list of pages a round names, one `<page> §n` a line)."""
    inside, level = [], 0
    for line in (text or "").splitlines():
        start, heading = PAGES_RE.match(line), HEADING_RE.match(line)
        if start:
            level = len(start.group(1))
            continue
        if level and heading and len(heading.group(1)) <= level:
            level = 0
        if level:
            inside.append(line)
    return "\n".join(inside)


def listing(text: str) -> str:
    """The lines that name pages without a `KB:` or `read`: the `## Book pages` list, and the headings under
    `## Book excerpts` (`### <page> §n`), not the passages pasted under them."""
    heads = [line for line in excerpts(text)[0].splitlines() if HEADING_RE.match(line)]
    return "\n".join([listed(text)] + heads)


def excerpts(text: str) -> tuple[str, str]:
    """The plan split into its `## Book excerpts` section and the rest."""
    inside, rest, level = [], [], 0
    for line in (text or "").splitlines():
        start, heading = EXCERPTS_RE.match(line), HEADING_RE.match(line)
        if start:
            level = len(start.group(1))
            continue
        if level and heading and len(heading.group(1)) <= level:
            level = 0
        (inside if level else rest).append(line)
    return "\n".join(inside), "\n".join(rest)


IMPLEMENTER_MARK = "## Target kernel (anchor)"
# the line the forge-say posts open with (container.sh's BOOK_POINTER)
POINTER = "Book rule (top of SKILL.md)"


def transcripts(base: Path) -> list[Path]:
    """The session transcripts under ``base`` (``<project>/<session>.jsonl``); none where it is missing or cannot be
    read (the container's /root/.claude/projects, read outside the container by another user)."""
    try:
        return sorted(base.glob("*/*.jsonl")) if base.is_dir() else []
    except OSError:
        return []


LANE_DIR_RE = re.compile(r"forge-lanes-.+-(\d+)$")
PLAN_PATH_RE = re.compile(r"orchestration/iter_(\d+)/((?:optimization_plan|lane_\d+)\.md)")


def implementer_runs(run: Path, after: str, until: str, rule: str = "") -> dict[str, dict]:
    """The implementer sessions that started in a round's window, after the previous round's result (``after``) and
    by this one's (``until``; iteration_result's `ts`, UTC): those under the container's /root/.claude/projects, else
    the run's claude_sessions copy, whose first user message is KernelForge's implementer prompt (it opens with the
    target kernel); a lane's implementer and a round of one implementer both count, the planning and analysis
    sessions do not. Each with what judging it against its own plan needs: {session: {"opened":
    pages opened with Read, "lane": its lane's number from the `forge-lanes-<id>-<k>` directory (None for a round of
    one implementer), "first": its first user message, "rule_skill": ``rule`` (the book rule's first line) in one of
    its skill attachments, the SKILL.md it carries, "rule_first": the rule or the posts' pointer to it in its first
    message}}. The two are apart: a SKILL.md changed mid-run reaches a lane's new session, not a prompt KernelForge
    put together before, and a forge-say message reaches the first message only while it fits KernelForge's
    4000 characters."""
    found: dict[str, dict] = {}
    for base in (Path("/root/.claude/projects"), run / "claude_sessions"):
        for session in transcripts(base):
            if session.name in found:
                continue
            start, first, opened, in_skill = None, None, [], False
            try:
                lines = session.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for line in lines:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if start is None and row.get("timestamp"):
                    start = row["timestamp"][:19].replace("T", " ")
                if (
                    rule
                    and not in_skill
                    and row.get("type") in ("attachment", "api-request-shape")
                    and rule in line
                ):
                    in_skill = True
                content = (row.get("message") or {}).get("content")
                if first is None and row.get("type") == "user":
                    first = (
                        content
                        if isinstance(content, str)
                        else " ".join(
                            str(item.get("text", "")) for item in content or [] if isinstance(item, dict)
                        )
                    )
                for item in content if isinstance(content, list) else []:
                    if (
                        isinstance(item, dict)
                        and item.get("type") == "tool_use"
                        and item.get("name") == "Read"
                    ):
                        path = str((item.get("input") or {}).get("file_path") or "")
                        if BOOK in path:
                            opened.append(BOOK + path.split(BOOK, 1)[1])
            if start is not None and after < start <= until and IMPLEMENTER_MARK in (first or "")[:400]:
                lane = LANE_DIR_RE.search(session.parent.name)
                found[session.name] = {
                    "opened": opened,
                    "lane": int(lane.group(1)) if lane else None,
                    "first": first or "",
                    "rule_skill": in_skill,
                    "rule_first": bool(rule) and (rule in (first or "") or POINTER in (first or "")),
                }
    return found


def rule_line(book: Path | None) -> str:
    """The book rule's first line as the campaign's SKILL.md carries it (book_prep.py puts it there), or "" where
    the book has none: what ``implementer_runs`` looks for in a session."""
    skill = book / "SKILL.md" if book is not None else None
    try:
        lines = skill.read_text(encoding="utf-8", errors="replace").splitlines() if skill else []
    except OSError:
        return ""
    return next((line.strip() for line in lines if line.startswith("Book first.")), "")


def session_plan(root: Path, n, run: dict, fallback: str) -> str:
    """The plan an implementer session was given: the orchestration plan file its first message names (a round of
    one implementer: "Read .../optimization_plan.md"), else its lane's file of round ``n`` (lane 1's is
    optimization_plan.md, lane k's lane_00k.md) where its first message carries that file's title, else
    ``fallback`` (the round's plan)."""
    first = run.get("first") or ""
    named = PLAN_PATH_RE.search(first)
    if named:
        path = root / "orchestration" / f"iter_{named.group(1)}" / named.group(2)
        if path.is_file():
            return path.read_text(encoding="utf-8", errors="replace")
    lane = run.get("lane")
    if lane and str(n).isdigit():
        name = "optimization_plan.md" if lane == 1 else f"lane_{lane:03d}.md"
        path = root / "orchestration" / f"iter_{int(n):03d}" / name
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
            title = next((line.strip() for line in text.splitlines() if line.startswith("# ")), "")
            if title and title in first:
                return text
    return fallback


def plan_named(text: str, book: Path | None) -> list[str]:
    """The pages a plan names: on a `KB: matched` or "read" line, in its `## Book pages` list, or heading a passage
    under its `## Book excerpts`."""
    named = pages(NAMING_RE, text, book)
    return named + [page for page in pages(ANY_RE, listing(text), book) if page not in named]


def lane_verdict(named: list[str], opened: set[str]) -> str:
    if named and not opened & set(named):
        return "MISSED"
    if not named and not opened:
        return "UNNAMED"
    return "READ"


def plan_of(root: Path, n, event: dict | None = None) -> str:
    """Round ``n``'s plan as its implementers got it: a lane round's lane plan (candidates/index.jsonl's `plan`); a
    round of one implementer (no `lane_id`), orchestration/iter_NNN/optimization_plan.md, which its prompt names (the
    index then holds a one-line direction). ``event``: the round's iteration_result, read from events.jsonl if not
    given."""
    if event is None:
        for line in (
            (root / "events.jsonl").read_text(encoding="utf-8", errors="replace").splitlines()
            if (root / "events.jsonl").is_file()
            else []
        ):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("type") == "iteration_result" and str(row.get("iter")) == str(n):
                event = row
    full = root / "orchestration" / f"iter_{int(n):03d}" / "optimization_plan.md"
    if event is not None and not event.get("lane_id") and full.is_file():
        return full.read_text(encoding="utf-8", errors="replace")
    plan = ""
    index = root / "candidates" / "index.jsonl"
    for line in index.read_text(encoding="utf-8", errors="replace").splitlines() if index.is_file() else []:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if str(row.get("iter")) == str(n):
            plan = row.get("plan") or ""
    return plan


def main() -> None:
    root, seen = Path(sys.argv[1]), int(sys.argv[2])
    book = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    # the rule as this campaign's SKILL.md carries it, to tell which implementer sessions it reached
    rule = rule_line(book)
    rounds = []
    for line in (root / "events.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "iteration_result":
            rounds.append(event)
    accounts = {}
    try:
        for row in json.loads((root / "dashboard.json").read_text(encoding="utf-8")).get("rounds") or []:
            accounts[row.get("iter")] = row.get("account") or ""
    except (OSError, ValueError):
        pass
    for i, event in enumerate(rounds[seen:], start=seen):
        n = event.get("iter")
        # the plan its implementers got (plan_of): the lane plan, or a round of one implementer's optimization_plan.md
        plan_text = plan_of(root, n, event)
        reads = list(event.get("skill_reads") or [])
        # skill_reads counts one lane's session; every implementer session of the round counts
        # iteration_result's `ts` ("2026-12-13 04:48:46") against a transcript's ("2026-12-13T04:30:00.000Z")
        after = str(rounds[i - 1].get("ts") or "").replace("T", " ")[:19] if i else ""
        until = str(event.get("ts") or "").replace("T", " ")[:19]
        runs = implementer_runs(root.parent.parent, after, until, rule)
        for run in runs.values():
            reads += [page for page in run["opened"] if page not in reads]
        opened = {read.removeprefix(BOOK) for read in reads}
        plan, lesson = lookups(plan_text), lookups(accounts.get(n, ""))
        named = pages(NAMING_RE, plan_text, book)
        # pages the plan lists under `## Book pages`, or heads a passage with under `## Book excerpts`, are named too (listing)
        named += [page for page in pages(ANY_RE, listing(plan_text), book) if page not in named]
        pasted, rest = excerpts(plan_text)
        named_outside = pages(NAMING_RE, rest, book)
        excerpted = [page for page in named_outside if page in pasted]
        pasted_lines = len([line for line in pasted.splitlines() if line.strip()])
        excerpt_note = "excerpts: none"
        if pasted:
            excerpt_note = f"excerpts {len(excerpted)}/{len(named_outside)} pages, {pasted_lines} lines"
        missed = [page for page in named if page not in opened]
        unopened = [page for page in pages(CLAIMING_RE, accounts.get(n, ""), book) if page not in opened]
        # MISSED: the plan named pages and no lane opened one; UNNAMED: it named none and no lane opened any page
        # (the rule asks a plan to name one, the topic's INDEX at least); any other round opened a page: READ
        # each lane against the plan it was given (a lane of several sessions: their pages together, its last plan)
        lanes: dict = {}
        for run in runs.values():
            key = run["lane"] if run["lane"] is not None else "solo"
            entry = lanes.setdefault(key, {"opened": set(), "plan": ""})
            entry["opened"] |= {page.removeprefix(BOOK) for page in run["opened"]}
            entry["plan"] = session_plan(root, n, run, plan_text)
        verdicts = {key: lane_verdict(plan_named(e["plan"], book), e["opened"]) for key, e in lanes.items()}
        result = event.get("lane_id")
        result = int(result) if str(result or "").isdigit() else ("solo" if "solo" in lanes else None)
        skip = ""
        if not runs:
            # no implementer session to judge: none ran (the round measured a candidate an earlier lane queued), or
            # none was copied out though skill_reads says one opened pages, which is not checked against a session.
            # No verdict on the book either way: the loop's count of breaches neither grows nor resets
            verdict = "SKIP"
            skip = " | no implementer session copied" if reads else " | no implementer ran"
        elif result in verdicts:
            verdict = verdicts[result]
            # the head's counts are the result lane's plan's
            named = plan_named(lanes[result]["plan"], book)
            # pages pasted under `## Book excerpts` are not pages opened: they stay missed
            missed = [page for page in named if page not in lanes[result]["opened"]]
        else:
            # no result lane to tell: READ where a lane read, MISSED where none did
            verdict = "READ" if "READ" in verdicts.values() else "MISSED"
        per_lane = ", ".join(
            f"{key} {verdicts[key]}{'*' if key == result else ''}"
            for key in sorted(verdicts, key=lambda k: (k == "solo", k if k != "solo" else 0))
        )
        print(
            f"{verdict} iter {n}: implementer opened {len(reads)} page(s) {', '.join(reads)[:200]}"
            f" | plan named {len(named)}, missed {len(missed)}: {', '.join(missed)[:200] or '-'}"
            f" | unopened claims: {', '.join(unopened)[:160] or '-'}"
            f" | {excerpt_note}"
            f" | plan: {'; '.join(plan)[:160] or '-'} | lesson: {'; '.join(lesson)[:160] or '-'}"
            f" | lanes: {per_lane or '-'}"
            f" | rule: SKILL.md {sum(r['rule_skill'] for r in runs.values())}/{len(runs)},"
            f" first message {sum(r['rule_first'] for r in runs.values())}/{len(runs)}{skip}"
        )


if __name__ == "__main__":
    main()
