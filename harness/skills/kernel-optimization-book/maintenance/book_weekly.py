#!/usr/bin/env python3
"""Gather what a week taught, for the week's change to this book: the candidates a person or an agent then decides,
one by one.

Three sources. The first two are written as JSON lines of candidates (`source`, `kind`, `where`, `text`, `signals`,
`state`, `id`):

- `prs`: the pull requests merged into the repository's main in a window, read through `gh` (GET only); a window of
  `PR_LIMIT` or more is refused rather than read in part. From each one read: the sections of its description; its
  inline review threads with the author's reply; its own fix and revert commits (squashed away on main, kept on the
  pull request); and the later commits on main that fix or revert the files it changed. A pull request not read is
  listed with why (`window.json`); a candidate the week does not decide says why in `skip` (`skip_reason`).
- `forge`: forge-loop campaigns' records. Each round's NEGATIVES, HELD-FIXED and DISPROOF lines; the planning
  agent's `KB: no-match` questions; directions kept with a gain, and directions whose expected gain was far from
  what was measured; operator messages (forge-say); the validator's findings and demotions
  (`$RUN/*_validate/*/report.json`); lanes dropped from a fan-out round; why a campaign stopped (`run_terminated`,
  `STOP_REASON` of node_forge.sh); and each failing tool command, with the book page that already names its error,
  when one does (a page that exists and still did not help). A campaign is named by its folder, its task folder
  `$RUN`, its workspace or its forge_experiments/.
- `drift`: the case pages whose Evidence pairs `book_case_kernels.py` reports as no longer stored with their
  kernels, one a line in `drift.tsv` (`drifted_pages`).

`carry` takes up what an earlier window left open (`carried.jsonl`): the candidates its run left for want of a test
or of a fact, and the claims its GPU check never measured, each at most `CARRIES` windows on.

`digest` writes the candidates to decide, by pull request with their texts (`digest.md`, and a file each under
`digest/`), and one a line (`todo.tsv`); `decisions` checks the table of decisions an agent or a person writes
against them (`decisions.tsv`: `<id> <decision> <page or -> <reason>`, tab-separated), in two parts reported apart:

- the candidates: every one decided, at most `DEFERRED_SHARE` of them deferred, each that leaves the book as it is
  with a reason of its own, one the book says already with the page's own line; and each that bears on how a kernel
  is written (`second_look`) with a line of `evidence.jsonl` that shows its answer was read (`check_evidence`). How
  many are to change the book is reported, never required; what they wrote is another question, which `written`
  answers from the change itself;
- the drifted pages, taken from the top until `DRIFT_PAGES` are refreshed or none is left; with `--manifest` (the
  claims), each refreshed page names its kernel folders and each has a claim of its own.

`written` reads the change, once it is applied: every candidate decided to change the book names the words it wrote
(`written` in evidence.jsonl), and they are on its page, were not there at the base, and are words the change added.
After the GPU check (`--results`) it tells what is still written from what was taken back, and by which claim.

    python maintenance/book_weekly.py prs --since 2026-12-03 --until 2026-12-09 --out week/   # prs.jsonl, window.json
    python maintenance/book_weekly.py forge <campaign> ... --out week/            # writes week/forge.jsonl
    python .../book_case_kernels.py > week/drift.txt                              # the case mappings' report
    python maintenance/book_weekly.py drift week/drift.txt --cases <mappings> --stack <file> --out week/
    python maintenance/book_weekly.py carry earlier/ --results results/ --out week/       # carried.jsonl
    python maintenance/book_weekly.py digest week/                                # digest.md, digest/, todo.tsv
    python maintenance/book_weekly.py decisions week/ --base origin/main --taken week/taken.jsonl    # decisions.tsv
    python maintenance/book_weekly.py written week/taken.jsonl --base origin/main # each lesson against the diff

`--ledger FILE` (with `prs`) skips the pull requests the file lists and, once their candidates are written, adds the
ones read; with it the candidates already in the output stay. Needs `gh` logged in for `prs`, and a checkout of the
repository with its main for the follow-ups and the drifted pages' folders (`--repo-dir`, default the one this book
is kept in). Writes nothing in the book.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from book_gaps import campaign_name, experiments_dir, lessons

SKILL_ROOT = Path(__file__).resolve().parent.parent

BODY_SECTION_RE = re.compile(
    r"^(#{2,4})\s*((?:Tradeoffs?|Not run|Risks?|Tried and left out|Known limits?|Limitations|Review fixes|"
    r"Review follow-ups?)\b.*)$",
    re.IGNORECASE | re.MULTILINE,
)
ACCEPTED_RE = re.compile(
    r"^\W*(fixed|confirmed|you were right|you're right|good catch|correction|changed|addressed|done|agreed)\b",
    re.IGNORECASE,
)
DECLINED_RE = re.compile(
    r"^\W*(kept|keeping|left for|pre-existing|by design|no change|not changing|won't|will not|out of scope)\b",
    re.IGNORECASE,
)
FIX_SUBJECT_RE = re.compile(
    r"^(fix|revert)\b|\bwithdraw|\bdrop\b.*\b(under|no faster|ties)|follow-ups? from|from .*review",
    re.IGNORECASE,
)
# The measurement bot's pull requests (stored speedups and times) are listed, not read: what they change reaches the
# book through the drifted pages. Every other pull request under `--under`, another bot's or app's included
# (shepherd's deliveries), is read whole.
MEASUREMENT_RE = re.compile(r"^perf: measurements\b")
PR_LIMIT = 1000  # gh's --limit: a window this full may have lost some, and a later window starts after it
# The sections of a description the week decides, by a word of their heading: what a change gave up. "Not run",
# "Risk" and the review sections say what was tested and how review went, which the threads themselves carry.
READ_SECTIONS = ("tradeoff", "known limit", "limitation", "tried and left out")
# a housekeeping commit, by the start of its subject: `chore: ...`, `fix(gemm): ruff ...`
HOUSEKEEPING_RE = re.compile(
    r"^(?:style|chore|ci|tests?|docs|build|merge)\b|"
    r"^\w+(?:\([\w-]*\))?:\s*(?:lint|format|typo|ruff|pre-commit|rebase)",
    re.IGNORECASE,
)
SHA_RE = re.compile(r"\b[0-9a-f]{7,40}\b")
# a later commit that changes the files of more pull requests than this is a change to shared files (a stack pin, a
# CI table), not a follow-up of any one of them
FOLLOWED_AT_MOST = 5
SIGNAL_WORDS = (
    "silently",
    "stale",
    "unwritten",
    "torch.empty",
    "gave up",
    "FAILED",
    "wrap",
    "2**31",
    "2^31",
    "4 GiB",
    "0.0 dB",
    "NaN",
    "overflow",
    "underflow",
    "out_of_contract",
    "no_workload",
    "not_faster",
    "no_qualifying_workload",
    "capture",
    "warm-up",
    "tie",
    "evict",
    "lru_cache",
    "synthetic",
    "SIMULATE_ACC",
    "never served",
    "aiter.plugin",
    "race",
    "barrier",
    "lgkmcnt",
    "fault",
    "hang",
    "timeout",
    "deadline",
    "uninitialized",
    "cancel",
    "revert",
)
# A word counts with no letter before it, in any of its forms: `hang` in "hangs", `barrier` in `s_barrier`, not
# `hang` in "change" nor `fault` in "default".
SIGNAL_RES = tuple(
    (word, re.compile(rf"(?<![A-Za-z]){re.escape(word)}", re.IGNORECASE)) for word in SIGNAL_WORDS
)
NUMBERS_RE = re.compile(r"\b\d+ of \d+\b|\d+(?:\.\d+)? dB|\d+(?:\.\d+)?×")


# What parts a review thread's text from its author's answer
ANSWER = "\n\nAuthor: "
# An answer that says the pull request changed for it: one of its paragraphs, a later reply too, opens with the fix, or
# it names the commit (a whole word of hex with a digit in it: "in feedback" names none)
FIXED_RE = re.compile(
    r"(?:^|\n\s*\n)\W*(?:fixed|done|addressed|removed)\b|\bfixed (?:in|by|with)\b|"
    r"\b(?:in|by) `?(?=[a-f]*\d)[0-9a-f]{7,40}\b",
    re.IGNORECASE,
)
# A kernel definition's folder: a thread on one is about how that kernel is written until its answer shows otherwise
KERNEL_FILE = "/impls/"
# What goes wrong inside a kernel, wherever the thread or the commit that names it is
HAZARDS = frozenset(
    ("race", "barrier", "lgkmcnt", "unwritten", "uninitialized", "NaN", "overflow", "underflow", "hang")
)


def answer(row: dict) -> str:
    """The author's answer in a review thread's text, '' when it has none."""
    return row["text"].partition(ANSWER)[2] if row.get("kind") == "review-thread" else ""


def second_look(row: dict) -> str:
    """What the author's answer says of a candidate that bears on how a kernel is written: `fixed` (the change was
    made for it), `answered` (not so: a rebuttal, or a defect left as it is, which only reading tells apart) or
    `unanswered`; '-' for any other candidate, which is dropped by a reason alone."""
    if row["kind"] == "unmeasured-claim":
        return "-"  # looked at when it was written: it lacks a measurement, not a reading
    if KERNEL_FILE not in (row.get("path") or "") and not HAZARDS & set(row.get("signals") or ()):
        return "-"
    text = answer(row)
    return "unanswered" if not text else "fixed" if FIXED_RE.search(text) else "answered"


def signals(text: str) -> list[str]:
    found = [word for word, pattern in SIGNAL_RES if pattern.search(text)]
    if NUMBERS_RE.search(text):
        found.append("numbers")
    return found


def candidate(source: str, kind: str, where: str, text: str, state: str = "", **extra) -> dict:
    text = text.strip()
    row = {
        "source": source,
        "kind": kind,
        "where": where,
        "text": text,
        "signals": signals(text),
        "state": state,
    }
    row.update(extra)
    row["id"] = hashlib.sha1(f"{kind}|{where}|{text[:400]}".encode()).hexdigest()[:12]
    return row


# ---------------------------------------------------------------------------------------------------- pull requests


class WindowTooFull(Exception):
    """A window with more merged pull requests than gh lists at once."""


GH_ATTEMPTS, GH_BACKOFF_SECONDS = 3, 20


def run_gh(args: tuple[str, ...], cwd: Path | None) -> str:
    """gh's output, tried GH_ATTEMPTS times: a large search through GitHub's GraphQL API fails now and then and
    passes when asked again. The last failure is raised with what gh said."""
    for attempt in range(1, GH_ATTEMPTS + 1):
        done = subprocess.run(["gh", *args], capture_output=True, text=True, cwd=cwd)
        if done.returncode == 0:
            return done.stdout
        if attempt < GH_ATTEMPTS:
            time.sleep(GH_BACKOFF_SECONDS * attempt)
    raise subprocess.CalledProcessError(done.returncode, ["gh", *args], done.stdout, done.stderr)


def gh_json(*args: str, cwd: Path | None = None):
    out = run_gh(args, cwd)
    if not out.strip():
        return []
    try:
        return json.loads(out)
    except ValueError:
        pass
    # `--paginate` prints one array per page, one after the other
    decoder, items, end = json.JSONDecoder(), [], 0
    while True:
        while end < len(out) and out[end].isspace():
            end += 1
        if end == len(out):
            return items
        page, end = decoder.raw_decode(out, end)
        items += page


def gh_paged(path: str) -> list:
    return gh_json("api", "--paginate", path)


def body_sections(body: str) -> list[tuple[str, str]]:
    """Each section of a description the pattern names, by its whole heading, to the next heading of its level or
    above: its own subsections stay in it."""
    out = []
    for match in BODY_SECTION_RE.finditer(body or ""):
        rest = body[match.end() :]
        nxt = re.search(rf"^#{{1,{len(match.group(1))}}}\s", rest, re.MULTILINE)
        out.append((match.group(2).strip(), rest[: nxt.start() if nxt else len(rest)].strip()))
    return out


def threads(comments: list) -> list[tuple[dict, list]]:
    roots, replies = {}, defaultdict(list)
    for comment in comments:
        if comment.get("in_reply_to_id"):
            replies[comment["in_reply_to_id"]].append(comment)
        else:
            roots[comment["id"]] = comment
    return [
        (root, sorted(replies.get(cid, []), key=lambda c: c["created_at"])) for cid, root in roots.items()
    ]


def reply_state(author: str, replies: list) -> tuple[str, str]:
    """How a pull request's author answered a thread, by the last of their replies that says so, and all they wrote:
    a first "not run yet" may be followed by the fix."""
    mine = [r.get("body") or "" for r in replies if (r.get("user") or {}).get("login") == author]
    if not mine:
        return "unanswered", ""
    state = "replied"
    for text in mine:
        if ACCEPTED_RE.search(text):
            state = "accepted"
        elif DECLINED_RE.search(text):
            state = "declined"
    return state, "\n\n".join(mine)


def _git(top: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(top), *args], capture_output=True, text=True).stdout.strip()


def follow_ups(top: Path, merged_at: str, files: list[str], number: int) -> list[tuple[str, str]]:
    """Commits on main after the merge that fix or revert a file the pull request changed: (sha, message)."""
    if not files:
        return []
    out = _git(top, "log", main_ref(top), f"--since={merged_at}", "--format=%H%x1f%B%x1e", "--", *files[:200])
    found = []
    for record in out.split("\x1e"):
        if "\x1f" not in record:
            continue
        sha, message = record.strip().split("\x1f", 1)
        subject = message.strip().splitlines()[0] if message.strip() else ""
        if f"(#{number})" in subject:
            continue
        if FIX_SUBJECT_RE.search(subject):
            found.append((sha[:10], message.strip()))
    return found


# gh's `files` of a pull request are its first 100
GH_FILES = 100


def pr_files(repo: str, pr: dict) -> list[str]:
    """The files a merged pull request changed: gh's list, or if absent or full, GitHub's whole list, paged
    (at most 3000). The commit on main does not give them: a merge commit's diff-tree lists nothing, and a rebased
    pull request's last commit only its own files."""
    files = [f["path"] for f in pr.get("files") or []]
    if pr.get("files") is not None and len(files) < GH_FILES:
        return files
    return [f["filename"] for f in gh_paged(f"repos/{repo}/pulls/{pr['number']}/files?per_page=100")]


def rest_login(login: str) -> str:
    """A login as GitHub's REST API writes it: gh writes an app's `app/<slug>`, REST `<slug>[bot]`."""
    return f"{login.removeprefix('app/')}[bot]" if login.startswith("app/") else login


@functools.cache
def main_ref(top: Path) -> str:
    """The checkout's main: origin's, another remote's fetched copy, or the local branch."""
    for ref in ("origin/main", "gh/main", "main"):
        if _git(top, "rev-parse", "--verify", "-q", ref):
            return ref
    raise SystemExit(f"{top} has no main to look for follow-ups in")


def search_window(since: str, until: str | None) -> str:
    """The window as one `merged:` qualifier: GitHub's older search, which some gh versions still use, takes two of
    them (`merged:>=X merged:<=Y`) as either one and lists every merged pull request."""
    return f"merged:{since}..{until}" if until else f"merged:>={since}"


def merged_in(pr: dict, since: str, until: str | None) -> bool:
    """Whether a pull request was merged in the window, by its merge day in UTC."""
    day = (pr.get("mergedAt") or "")[:10]
    return since <= day <= (until or "9999-12-31")


def skip_reason(row: dict, named: set[str] | frozenset[str] = frozenset(), under: str | None = None) -> str:
    """Why the week does not decide a candidate of a pull request it reads, or '' when it does. `named`: the
    commits (their first 7 hex digits) that the author's accepted replies on the threads of that pull request the
    week decides name."""
    kind = row["kind"]
    if kind == "description":
        section = (row.get("section") or "").lower()
        return "" if any(word in section for word in READ_SECTIONS) else f"its {row.get('section')} section"
    if kind == "review-thread":
        if row.get("state") == "unanswered":
            return "its author did not answer it"
        outside = under and row.get("path") and not row["path"].startswith(under)
        return f"on a file outside {under}" if outside else ""
    if kind == "fix-commit":
        if HOUSEKEEPING_RE.search(row["text"]) and not row["signals"]:
            return "a housekeeping commit"
        if row["where"].rsplit("/", 1)[-1][:7] in named:
            return "the fix an accepted review thread names"
        return ""
    if kind == "follow-up" and len(row.get("follows") or ()) > FOLLOWED_AT_MOST:
        return f"it changes the files of {len(row['follows'])} of the window's pull requests"
    return ""  # a revert is always decided


def collect_prs(
    since: str,
    until: str | None,
    repo: str,
    repo_dir: Path,
    ledger: Path | None,
    base: str = "main",
    under: str | None = None,
) -> tuple[list[dict], list[dict]]:
    """The candidates of the window's pull requests into `base` that `ledger` does not list, and the ledger's lines
    for those, to add once the candidates are written, each with why it was not read (`skip`, '' when it was)."""
    query = (
        "pr",
        "list",
        "--repo",
        repo,
        "--state",
        "merged",
        "--base",
        base,
        "--search",
        search_window(since, until),
        "--limit",
        str(PR_LIMIT),
        "--json",
    )
    fields = "number,title,author,mergedAt,body"
    try:
        prs = gh_json(*query, fields + ",files")
    except subprocess.CalledProcessError as exc:
        # A busy week can time out even after retries. Keep the same window and fetch
        # each PR's files through the paginated endpoint only when we need them.
        if not re.search(
            r"\b(502|503|504)\b|timed? ?out|timeout|GraphQL: Something went wrong",
            exc.stderr or "",
            re.IGNORECASE,
        ):
            raise
        print("book_weekly.py prs: listing files separately after a failed bulk query", file=sys.stderr)
        prs = gh_json(*query, fields)
    if len(prs) >= PR_LIMIT:
        raise WindowTooFull(
            f"{len(prs)} pull requests merged into {base} from {since} to {until or 'now'}: gh lists at most "
            f"{PR_LIMIT}, so some may be missing; read a shorter window"
        )
    outside = sum(not merged_in(pr, since, until) for pr in prs)
    if outside:
        print(
            f"book_weekly.py prs: gh listed {outside} pull requests merged outside {since} to {until or 'now'}, "
            "left out",
            file=sys.stderr,
        )
    prs = [pr for pr in prs if merged_in(pr, since, until)]
    done = set()
    if ledger and ledger.is_file():
        done = {json.loads(line)["pr"] for line in ledger.read_text().splitlines() if line.strip()}
    # carried: each fix and revert commit of the pull requests read, by its SHA, and the first that carries it
    rows, read, followed, carried = [], [], {}, {}
    # the pull requests' paths are the repository's: git runs from its top
    top = Path(_git(repo_dir, "rev-parse", "--show-toplevel") or repo_dir)
    for pr in sorted(prs, key=lambda p: p["number"]):
        number, author = pr["number"], rest_login((pr.get("author") or {}).get("login", ""))
        if number in done:
            continue
        # why it is not read, '' when it is: the measurement bot's files, thousands, are not asked for
        files, why = [], "the measurement bot's: what it measured reaches the book through the drifted pages"
        if not MEASUREMENT_RE.match(pr["title"]):
            files = pr_files(repo, pr)
            why = f"no file under {under}" if under and not any(f.startswith(under) for f in files) else ""
        read.append({"pr": number, "merged": pr["mergedAt"], "title": pr["title"], "skip": why})
        if why:
            continue
        url = f"https://github.com/{repo}/pull/{number}"
        mine, named = [], set()
        commits = gh_paged(f"repos/{repo}/pulls/{number}/commits")
        for title, text in body_sections(pr.get("body") or ""):
            if text:
                row = candidate("pr", "description", f"{url} ({title})", text, pr=number, section=title)
                row["skip"] = skip_reason(row)
                mine.append(row)
        for root, replies in threads(gh_paged(f"repos/{repo}/pulls/{number}/comments")):
            state, reply = reply_state(author, replies)
            text = (root.get("body") or "") + (f"{ANSWER}{reply}" if reply else "")
            row = candidate(
                "pr",
                "review-thread",
                root.get("html_url") or url,
                text,
                state,
                reviewer=(root.get("user") or {}).get("login"),
                path=root.get("path"),
                pr=number,
            )
            row["skip"] = skip_reason(row, under=under)
            # what a short answer stands on ("Fixed in abc1234."): the messages of the commits it names
            row["commits"] = {
                commit["sha"][:10]: (commit.get("commit") or {}).get("message") or ""
                for commit in commits
                if any(commit["sha"].startswith(sha) for sha in SHA_RE.findall(reply))
            }
            if state == "accepted" and not row["skip"]:
                # the fix a thread the week decides names is decided with it
                named.update(sha[:7] for sha in SHA_RE.findall(reply))
            mine.append(row)
        for commit in commits:
            message = (commit.get("commit") or {}).get("message") or ""
            subject = message.splitlines()[0] if message else ""
            if FIX_SUBJECT_RE.search(subject) or len(signals(message)) >= 2:
                kind = "revert" if subject.lower().startswith("revert") else "fix-commit"
                row = candidate("pr", kind, f"{url}/commits/{commit['sha'][:10]}", message, pr=number)
                row["skip"] = skip_reason(row, named, under)
                # a pull request stacked on another carries its commits too: the first one decides them
                first = carried.setdefault(commit["sha"], number)
                if first != number and not row["skip"]:
                    row["skip"] = f"an earlier pull request of the window carries it too (#{first})"
                mine.append(row)
        mine_files = [path for path in files if path.startswith(under or "")]
        for sha, message in follow_ups(top, pr["mergedAt"], mine_files, number):
            if sha in followed:
                # a commit that changes the files of several of the window's pull requests is one candidate
                followed[sha]["follows"].append(number)
                continue
            kind = "revert" if message.lower().startswith("revert") else "follow-up"
            followed[sha] = candidate(
                "pr", kind, f"https://github.com/{repo}/commit/{sha}", message, pr=number, follows=[number]
            )
            mine.append(followed[sha])
        for row in mine:
            row.update(merged=pr["mergedAt"], title=pr["title"])
        rows += mine
    # a later commit's `follows` is whole once every pull request is read
    for row in followed.values():
        row["skip"] = skip_reason(row, under=under)
    return rows, read


# ---------------------------------------------------------------------------------------------------------- forge

LESSON_LINE_RE = re.compile(
    r"^\s*[-*]?\s*(?:\*\*)?(NEGATIVES|HELD-FIXED|DISPROOF)(?:\*\*)?:\s*(.+)$", re.MULTILINE
)
PLAN_NO_MATCH_RE = re.compile(
    r"(?:\*\*)?`?(?:Book|KB)(?:\*\*)?:(?:\*\*)?\s*`?no-match\b`?[.:;,—\s-]*(.*)", re.IGNORECASE
)
INSTRUCTION_RE = re.compile(r"\b(?:log the|record|write|unless|if (?:it|the|they)|would)\b", re.IGNORECASE)
DROPPED_RE = re.compile(
    r"\[lane \d+\][^\n]*(?:no longer applies; dropped|rejected:[^\n]*)|round dropped joint lane[^\n]*"
)
ERROR_RE = re.compile(
    r"(?:LLVM ERROR|RuntimeError|AssertionError|ValueError|HSA_STATUS_ERROR|error):\s*([^\n]{12,160})"
)


def _json_lines(path: Path) -> list[dict]:
    rows = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


@functools.cache
def book_texts() -> tuple[tuple[str, str], ...]:
    """Each page of this book and its text, its whitespace folded to one space, in the order of their paths."""
    return tuple(
        (
            page.relative_to(SKILL_ROOT).as_posix(),
            re.sub(r"\s+", " ", page.read_text(encoding="utf-8", errors="replace")),
        )
        for page in sorted(SKILL_ROOT.rglob("*.md"))
        if "cases/sources/" not in page.as_posix()
    )


def book_page_naming(error: str) -> str | None:
    """The page of this book whose text already holds the error's distinctive part, if one does."""
    needle = re.sub(r"\s+", " ", error).strip()[:60]
    if len(needle) < 12:
        return None
    return next((page for page, text in book_texts() if needle in text), None)


def collect_forge(paths: list[Path]) -> list[dict]:
    rows = []
    for path in paths:
        root = experiments_dir(path)
        if root is None:
            print(f"skipped {path}: no forge_experiments/ with lessons/ or events.jsonl", file=sys.stderr)
            continue
        campaign = campaign_name(root)

        def where(what: str, campaign: str = campaign) -> str:
            return f"{campaign}:{what}"

        events = _json_lines(root / "events.jsonl")
        for event in events:
            if event.get("type") == "operator_message_consumed":
                rows.append(
                    candidate(
                        "forge", "forge-say", where("operator"), event.get("text") or "", campaign=campaign
                    )
                )
            elif event.get("type") == "run_terminated":
                rows.append(
                    candidate(
                        "forge",
                        "stop",
                        where("run_terminated"),
                        f"{event.get('reason')}: best {event.get('best_mean_case_speedup')}",
                        campaign=campaign,
                    )
                )
        try:
            dashboard = json.loads((root / "dashboard.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            dashboard = {}
        for name, lesson in lessons(root):
            for kind, text in LESSON_LINE_RE.findall(lesson):
                if text.strip().lower().rstrip(".") in ("none", "no", "n/a", "untested"):
                    continue
                rows.append(candidate("forge", kind.lower(), where(name), text, campaign=campaign))
        for direction in (dashboard.get("directions") or {}).get("ledger") or []:
            gain, expected = direction.get("gain_pct"), direction.get("expected_gain_pct")
            text = (
                f"{direction.get('title')} [{direction.get('category')}]: status {direction.get('status')}, "
                f"expected {expected}%, measured {gain}%; {direction.get('expected_gain_reason') or ''}"
            )
            if direction.get("status") == "KEPT" and (gain or 0) >= 2:
                rows.append(
                    candidate(
                        "forge", "kept-direction", where(direction.get("id") or "?"), text, campaign=campaign
                    )
                )
            elif (
                (direction.get("attempts") or 0) > 0
                and isinstance(expected, (int, float))
                and isinstance(gain, (int, float))
                and expected >= 3
                and gain < expected / 3
            ):
                rows.append(
                    candidate(
                        "forge", "misprediction", where(direction.get("id") or "?"), text, campaign=campaign
                    )
                )
        for plan in _json_lines(root / "candidates" / "index.jsonl"):
            for line in (plan.get("plan") or "").splitlines():
                match = PLAN_NO_MATCH_RE.search(line)
                if match and not INSTRUCTION_RE.search(line[: match.start()]):
                    rows.append(
                        candidate(
                            "forge",
                            "no-match",
                            where(f"iter_{int(plan.get('iter') or 0):03d}"),
                            match.group(1),
                            campaign=campaign,
                        )
                    )
        run = root.parent.parent
        # a timed report moves a workload's failures (`numeric_mismatch`, `not_faster`, ...) from `findings` to
        # `demotions`; the same failure on several workloads differs in its numbers alone, and counts as one
        findings, first = Counter(), {}
        for report in sorted(run.glob("*_validate/*/report.json")):
            try:
                data = json.loads(report.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            for validator in data.get("validators") or []:
                for finding in [*(validator.get("findings") or []), *(validator.get("demotions") or [])]:
                    detail = (finding.get("detail") or "")[:120]
                    key = (finding.get("code"), re.sub(r"\d+(?:\.\d+)?", "#", detail))
                    findings[key] += 1
                    first.setdefault(key, detail)
        for key, n in findings.most_common():
            rows.append(
                candidate(
                    "forge",
                    "validate-finding",
                    where("validate"),
                    f"{key[0]} x{n}: {first[key]}",
                    campaign=campaign,
                )
            )
        # forge_loop.log: beside workspace/ when the loop is started by hand, under logs/ of node_forge.sh's folder
        for log in (run / "forge_loop.log", run.parent / "logs" / "forge_loop.log"):
            if log.is_file():
                for line in DROPPED_RE.findall(log.read_text(encoding="utf-8", errors="replace")):
                    rows.append(
                        candidate("forge", "dropped-lane", where("forge_loop.log"), line, campaign=campaign)
                    )
        progress = run.parent / "progress"
        if progress.is_file():
            for line in progress.read_text(encoding="utf-8", errors="replace").splitlines():
                if "STOP_REASON" in line or "STOP --now" in line:
                    rows.append(candidate("forge", "stop", where("progress"), line, campaign=campaign))
        seen = set()
        for commands in sorted((root / "analysis").glob("*/*/commands.jsonl")):
            for command in _json_lines(commands):
                reason = command.get("failure_reason") or ""
                for error in ERROR_RE.findall(reason):
                    if error in seen:
                        continue
                    seen.add(error)
                    page = book_page_naming(error)
                    rows.append(
                        candidate(
                            "forge",
                            "tool-failure",
                            where("analysis"),
                            error,
                            campaign=campaign,
                            book_page=page,
                            state="in the book" if page else "not in the book",
                        )
                    )
    return rows


# ---------------------------------------------------------------------------------------------------------- drift

DRIFT_RE = re.compile(r"^DRIFT (cases/\S+\.md) .+?: (\d+) of its \d+ speedup")
SUMMARY_RE = re.compile(r"^\d+ case pages listed, ")
DRIFT_COLUMNS = ("id", "page", "stack", "lines", "pairs", "kernels", "changed", "fingerprint", "reviewed")


class ReportCut(Exception):
    """A report of book_case_kernels.py that did not run to its end, or with a DRIFT line this tool cannot read."""


def changed_at(top: Path, path: str) -> int:
    """When the checkout's HEAD last changed a path, in seconds since the epoch; 0 when it never did."""
    return int(_git(top, "log", "-1", "--format=%ct", "HEAD", "--", path) or 0)


def mapping(cases: Path, page: str) -> list[dict]:
    """The entries of a case page's mapping file (its `sources`); none when it has no file."""
    try:
        record = json.loads((cases / f"{Path(page).stem}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [entry for entry in (record.get("sources") or {}).values() if isinstance(entry, dict)]


def mapped_folders(cases: Path, page: str) -> list[str]:
    """The kernel folders a case page's mapping file names, from the checkout's top (its `sources`' `dir`)."""
    return sorted(
        {
            role["dir"]
            for entry in mapping(cases, page)
            for role in entry.values()
            if isinstance(role, dict) and isinstance(role.get("dir"), str)
        }
    )


def definition_resolver(cases: Path):
    """How a mapping entry names the kernel definition it is taken from: the resolver kept beside the case mappings
    (`book_sources.py`, which finds the definition in the entry's folder by its anchor lines)."""
    tool = cases.parent / "book_sources.py"
    spec = importlib.util.spec_from_file_location("book_sources_beside_the_cases", tool)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.definition_path


def fingerprint(lines: list[str]) -> str:
    """What a page's drift is: its DRIFT lines, which name the pairs not stored; it changes when main stores new
    values for the page's kernels or the page changes its pairs."""
    return hashlib.sha1("\n".join(sorted(lines)).encode()).hexdigest()[:12]


REVIEWED = "not-drifted"  # the decision a page is taken last for while its drift stays the same


def reviewed_before(folder: Path | None) -> dict[str, str]:
    """Per drifted page id, its fingerprint when an earlier run found nothing to refresh on it (`REVIEWED`): by that
    run's decisions.tsv, or for a page it has no line for (one taken last is seldom decided) by its drift.tsv's
    `reviewed`; both in `folder`."""
    if folder is None:
        return {}
    decided = {
        fields[0]: fields[1] for _, fields in decision_lines(folder / "decisions.tsv") if len(fields) == 4
    }
    return {
        row["id"]: row["fingerprint"]
        for row in read_tsv(folder / "drift.tsv")
        if row.get("fingerprint") and decided.get(row["id"], row.get("reviewed")) == REVIEWED
    }


def drifted_pages(
    report: str, top: Path, cases: Path, stack: str, reviewed: dict | None = None, resolve=None
) -> list[dict]:
    """book_case_kernels.py's DRIFT lines, one row a page: its Evidence lines (or "the text") and pairs no longer
    stored; whether main stored the values of a kernel definition the page is taken from after `stack` last changed
    (`new`: the commit that wrote the definition, whose file name changes with its values), of none (`old`), or the
    page resolves to no definition (`-`); and a page an earlier run found nothing to refresh on with the same drift
    (`reviewed`, by its fingerprint). Taken in this order: not reviewed first, `new`, then the most drifted pairs."""
    if not any(SUMMARY_RE.match(line) for line in report.splitlines()):
        raise ReportCut("the report has no summary line: book_case_kernels.py did not run to its end")
    resolve = resolve or definition_resolver(cases)
    pages: dict[str, list[str]] = defaultdict(list)
    pairs: Counter = Counter()
    for line in report.splitlines():
        match = DRIFT_RE.match(line)
        if match:
            pages[match.group(1)].append(line)
            pairs[match.group(1)] += int(match.group(2))
        elif line.startswith("DRIFT "):
            raise ReportCut(f"a DRIFT line this tool cannot read, its page would be dropped: {line[:120]}")
    stacked = changed_at(top, stack)
    rows = []
    for page, lines in pages.items():
        # an entry that resolves to no definition counts among the entries
        entries = mapping(cases, page)
        definitions = sorted({resolve(top, entry) for entry in entries} - {""})
        times = [changed_at(top, definition) for definition in definitions]
        after = sum(when > stacked for when in times)
        ident, mark = f"drift:{Path(page).stem}", fingerprint(lines)
        rows.append(
            {
                "id": ident,
                "page": page,
                "stack": "-" if not definitions or not stacked else ("new" if after else "old"),
                "lines": len(lines),
                "pairs": pairs[page],
                "kernels": f"{after}/{len(entries)}",
                "changed": time.strftime("%Y-%m-%d", time.gmtime(max(times))) if any(times) else "-",
                "fingerprint": mark,
                "reviewed": REVIEWED if (reviewed or {}).get(ident) == mark else "-",
            }
        )
    order = {"new": 0, "-": 1, "old": 2}
    return sorted(
        rows,
        key=lambda row: (
            row["reviewed"] != "-",
            order[row["stack"]],
            -row["pairs"],
            -row["lines"],
            row["page"],
        ),
    )


def write_tsv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join("\t".join(str(row[column]) for column in columns) + "\n" for row in rows)
    path.write_text("\t".join(columns) + "\n" + body, encoding="utf-8")


def read_tsv(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    if not lines:
        return []
    head = lines[0].split("\t")
    return [dict(zip(head, line.split("\t"))) for line in lines[1:] if line.strip()]


# --------------------------------------------------------------------------------------------------------- digest

# `look`: `second_look`; `answer`: how many words the author answered with, which the summary does not show
TODO_COLUMNS = ("id", "pr", "kind", "state", "look", "answer", "summary")
KIND_ORDER = ("description", "review-thread", "fix-commit", "follow-up", "revert")
TEXT_CHARS = 2400  # of a candidate's text in the digest, but its author's answer, whole; prs.jsonl holds all


def one_line(text: str, chars: int) -> str:
    folded = re.sub(r"\s+", " ", text).strip()
    return folded if len(folded) <= chars else folded[: chars - 1] + "…"


def week_rows(folder: Path) -> dict[str, dict]:
    """The candidates of a week's files, by id: one an earlier window left open and this one reads again is carried."""
    rows = []
    for name in ("prs.jsonl", "forge.jsonl", "carried.jsonl"):
        rows += _json_lines(folder / name)
    return {row["id"]: row for row in rows}


def cut(text: str) -> str:
    return text if len(text) <= TEXT_CHARS else text[:TEXT_CHARS] + " …"


def digest(folder: Path) -> tuple[str, list[dict]]:
    """The week's candidates to decide, by pull request (forge records by campaign) with their texts, then the
    drifted case pages and what was not read; and the same candidates one a line, in that order."""
    unique = list(week_rows(folder).values())
    todo = [row for row in unique if not row.get("skip")]
    try:
        window = json.loads((folder / "window.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        window = {}
    titles = {entry["pr"]: entry.get("title", "") for entry in window.get("prs", [])}
    drift = read_tsv(folder / "drift.tsv")

    groups: dict[str, list[dict]] = defaultdict(list)
    for row in todo:
        if row["source"] == "claim":
            key = "claims no GPU measured"
        else:
            key = f"#{row['pr']}" if row["source"] == "pr" else f"forge {row.get('campaign', '?')}"
        groups[key].append(row)

    def group_order(key: str) -> tuple:
        return (0, int(key[1:]), "") if key.startswith("#") else (1, 0, key)

    def kind_order(row: dict) -> tuple:
        kind = row["kind"]
        return (KIND_ORDER.index(kind) if kind in KIND_ORDER else len(KIND_ORDER), kind, row["where"])

    listed = window.get("prs", [])
    lines = [
        f"# The week's candidates: {len(todo)} to decide, in {len(groups)} groups; {len(drift)} drifted case pages",
        "",
    ]
    if window:
        read = [entry for entry in listed if not entry.get("skip")]
        lines += [
            f"Window {window.get('since')} to {window.get('until')}: {len(listed)} pull requests merged, "
            f"{len(read)} read, {len(listed) - len(read)} listed only (Not read, below).",
            "",
        ]
    to_decide = Counter(row["kind"] for row in todo)
    dropped = Counter(row["kind"] for row in unique if row.get("skip"))
    lines += ["| kind | to decide | not decided |", "|---|---|---|"]
    for kind in sorted(set(to_decide) | set(dropped), key=lambda kind: -to_decide[kind]):
        lines.append(f"| {kind} | {to_decide[kind]} | {dropped[kind]} |")
    table = []
    for key in sorted(groups, key=group_order):
        items = sorted(groups[key], key=kind_order)
        title = titles.get(int(key[1:]), "") if key.startswith("#") else ""
        merged = (items[0].get("merged") or "")[:10]
        lines += [
            "",
            f"## {key}" + (f": {title}" if title else "") + (f" (merged {merged})" if merged else ""),
        ]
        for item in items:
            state = f" [{item['state']}]" if item.get("state") else ""
            where = f" `{item['path']}`" if item.get("path") else ""
            section = f" ({item['section']})" if item.get("section") else ""
            look, reply = second_look(item), answer(item)
            text = cut(item["text"].partition(ANSWER)[0] if reply else item["text"])
            if reply:
                text += ANSWER + reply  # the last word may be what counts
            lines += [
                "",
                f"### `{item['id']}` {item['kind']}{section}{state}{where}"
                + ("" if look == "-" else f" (second look: {look})"),
                "",
                item["where"],
                *(
                    ["", f"Carried, window {item['carried']} of {CARRIES}: {item['open']}"]
                    if item.get("carried")
                    else []
                ),
                "",
                *(f"> {line}" for line in text.splitlines()),
            ]
            if reply and len(words(reply)) < QUOTE_WORDS:
                for sha, message in (item.get("commits") or {}).items():
                    lines += ["", f"The commit it names, `{sha}`:", ""]
                    lines += [f"> {line}" for line in cut(message).splitlines()]
            table.append(
                {
                    "id": item["id"],
                    "pr": item["pr"] if item["source"] == "pr" else item.get("campaign", "-"),
                    "kind": item["kind"],
                    "state": item.get("state") or "-",
                    "look": look,
                    "answer": len(reply.split()),
                    "summary": one_line(item["text"].partition(ANSWER)[0] if reply else item["text"], 160),
                }
            )
    if drift:
        lines += ["", "## Drifted case pages", "", "| " + " | ".join(DRIFT_COLUMNS) + " |"]
        lines.append("|" + "---|" * len(DRIFT_COLUMNS))
        lines += ["| " + " | ".join(row[column] for column in DRIFT_COLUMNS) + " |" for row in drift]
    unread_prs = [entry for entry in listed if entry.get("skip")]
    why = Counter((row["kind"], re.sub(r" \(#\d+\)$", "", row["skip"])) for row in unique if row.get("skip"))
    if unread_prs or why:
        lines += ["", "## Not read", ""]
        lines += [f"- #{entry['pr']} {entry.get('title', '')}: {entry['skip']}" for entry in unread_prs]
        if why:
            lines += ["", "| kind | why it is not decided | candidates |", "|---|---|---|"]
            lines += [f"| {kind} | {reason} | {n} |" for (kind, reason), n in why.most_common()]
    return "\n".join(lines) + "\n", table


def split_digest(text: str) -> dict[str, str]:
    """The digest by group, a file name each: a pull request's candidates are read together, and the whole is more
    than one reading takes in."""
    parts = {}
    for part in re.split(r"(?m)^(?=## )", text)[1:]:
        head = part.splitlines()[0][3:]
        name = re.match(r"#(\d+)", head)
        parts[(name.group(1) if name else re.sub(r"\W+", "-", head).strip("-")[:60]) + ".md"] = part
    return parts


# -------------------------------------------------------------------------------------------------------- carried

CARRIES = 3  # windows a candidate or a claim left open is taken up in, at most
LEFT_OPEN = ("needs-claim-no-test", "deferred")  # the decisions that leave a candidate open
UNMEASURED = (
    "infrastructure",
    "time-limit",
    "run-failed",
    "incomplete",
)  # why a claim has no measurement (book_verify.py)


def left_open(folder: Path) -> list[dict]:
    """The candidates decisions.tsv leaves open, whole, each with what its reason says is missing (`open`)."""
    rows = week_rows(folder)
    return [
        {**rows[fields[0]], "open": fields[3]}
        for _, fields in decision_lines(folder / "decisions.tsv")
        if len(fields) == 4 and fields[1] in LEFT_OPEN and fields[0] in rows
    ]


def unmeasured_claims(folder: Path, results: Path) -> list[dict]:
    """The claims of an earlier window's GPU check that no GPU measured, as candidates, each with its script when it
    has one (kept with that run's decisions, under `verify/`). Those that only refresh a page are left to `drift`: its
    change was taken back, so its numbers have drifted still. Where no GPU check left results, that run's own claims
    are all unmeasured. What cannot be read is passed over: it may not stop a week."""
    try:
        checked = json.loads((results / "results.json").read_text(encoding="utf-8"))
        claims = json.loads((results / "manifest.json").read_text(encoding="utf-8"))["claims"]
        found = {ident: entry for ident, entry in checked["claims"].items() if isinstance(entry, dict)}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        checked, found, claims = {}, None, read_claims(folder / "verify/manifest.json")
    claims = [
        claim
        for claim in (claims if isinstance(claims, list) else [])
        if isinstance(claim, dict)
        and isinstance(claim.get("id"), str)
        and isinstance(claim.get("page"), str)
        and isinstance(claim.get("test"), dict)
    ]
    if found is None:
        never = {"cause": "infrastructure", "reason": "no GPU check of it left results"}
        found = {claim["id"]: never for claim in claims}
    pages = {row["id"]: row["page"] for row in read_tsv(folder / "drift.tsv")}
    refreshed = {
        (pages[fields[0]], under.strip().rstrip("/"))
        for _, fields in decision_lines(folder / "decisions.tsv")
        if len(fields) == 4 and fields[1] == "refreshed" and fields[0] in pages
        for under in fields[2].split(",")
    }
    # what this window had taken up already: a claim that comes from it is the same one written again, and its windows
    # go on counting. It comes from the ids it names; only one that names none is known by its test, and never as one
    # that another claim names
    taken_up = _json_lines(folder / "carried.jsonl")
    by_id = {row["id"]: row for row in taken_up}
    spoken_for = {ident for claim in claims for ident in sources(claim)}
    by_test = {row.get("test"): row for row in taken_up if row["id"] not in spoken_for}
    rows = []
    for claim in claims:
        result = found.get(claim["id"]) or {}
        under = str(claim["test"].get("under") or "").rstrip("/")
        if result.get("cause") not in UNMEASURED:
            continue
        # one written for a lesson too is no refresh alone: `drift` finds old numbers again, not the lesson
        if (claim["page"], under) in refreshed and all(
            ident.startswith("drift:") for ident in sources(claim)
        ):
            continue
        told = {
            key: claim[key]
            for key in ("page", "old", "new", "copies", "test", "expect", "old_expect", "tolerance")
            if key in claim
        }
        script = folder / "verify" / Path(str(claim["test"].get("file") or "-")).name
        if script.is_file():
            told["script"] = script.read_text(encoding="utf-8", errors="replace")
        text, run = json.dumps(told, ensure_ascii=False, indent=1), checked.get("run_url") or "-"
        row = candidate("claim", "unmeasured-claim", run, text)
        # the id is this run's: two claims may open with the same words. `about` is the same in every window
        row["id"] = hashlib.sha1(f"{run}|{claim['id']}|{text}".encode()).hexdigest()[:12]
        row["test"] = same_test(claim, told.get("script"))
        named = sources(claim)
        from_before = [by_id[ident] for ident in named if ident in by_id]
        if not named and row["test"] in by_test:
            from_before = [by_test[row["test"]]]
        oldest = max(from_before, key=lambda before: before.get("carried", 0), default={})
        row["about"] = oldest.get("about") or oldest.get("id") or row["id"]
        row["open"] = f"{result['cause']}: {result.get('reason', '')}"
        rows.append({**row, "carried": oldest.get("carried", 0)})
    return rows


def sources(claim: dict) -> list[str]:
    """The ids a claim says it was written for."""
    named = claim.get("candidates")
    return [ident for ident in named if isinstance(ident, str)] if isinstance(named, list) else []


def same_test(claim: dict, script: str | None) -> str:
    """What a claim measures, whatever its words, its id and its script's file are called: its page and the values it
    expects, with the script's own text, or with the kernels and the sizes a validate run takes."""
    test = claim["test"]
    if test.get("kind") == "script":
        what = (
            "\n".join(line.rstrip() for line in script.strip().splitlines()) if script else test.get("file")
        )
    else:
        what = [str(test.get("under")).rstrip("/"), test.get("where")]
    expected = claim.get("expect") if isinstance(claim.get("expect"), list) else []
    values = sorted({str(entry.get("value")) for entry in expected if isinstance(entry, dict)})
    return hashlib.sha1(json.dumps([claim["page"], what, values], sort_keys=True).encode()).hexdigest()[:12]


def carry(folder: Path, results: Path | None) -> list[dict]:
    """What an earlier run (its artifact, `folder`) and its GPU check (`results`) left open, for this window to
    decide: `carried` counts the windows, and one past `CARRIES` is listed with what it still lacks, not decided."""
    rows = _json_lines(folder / "open.jsonl") + (unmeasured_claims(folder, results) if results else [])
    out = []
    for row in rows:
        carried = row.get("carried", 0) + 1
        skip = f"left open in {CARRIES} windows, still missing: {row['open']}" if carried > CARRIES else ""
        out.append({**row, "carried": carried, "skip": skip})
    return out


# ------------------------------------------------------------------------------------------------------ decisions

CANDIDATE_DECISIONS = (
    "changed",  # the book now says what it teaches
    "corrected",  # a line of the corrections table
    "qualified",  # a line of the corrections table
    "already-in-book",  # a page says it already
    "no-general-lesson",  # its condition holds for one kernel's own code alone
    "not-kernel-knowledge",  # process, tests or CI, not how a kernel is written or measured
    "repo-rule",  # one of this repository's own rules: for the pull request's body
    "serving-defect",  # a kernel serving today still has the defect: left out
    "needs-claim-no-test",  # a claim a GPU must confirm that no test can be written for: for the body
    "deferred",  # none of these yet, with what is missing to decide it
)
DRIFT_DECISIONS = ("refreshed", "not-drifted", "cannot-check-alone", "corrected", "old-stack", "deferred")
ON_A_PAGE = ("changed", "corrected", "qualified", "already-in-book")
CHANGES = ("changed", "corrected", "qualified", "refreshed")  # a decision that changes the book
# the decisions that leave the book as it is with nothing else to check: each gives a reason of its own
OWN_REASON = (
    "no-general-lesson",
    "not-kernel-knowledge",
    "repo-rule",
    "serving-defect",
    "needs-claim-no-test",
    "cannot-check-alone",
    "deferred",
)
DEFERRED_SHARE = 0.2  # of the candidates, at most, and one in a window of fewer than five
DRIFT_PAGES = 5  # drifted pages refreshed a run, at least (until none is left to take)
MOVE_RE = re.compile(r"\d+(?:\.\d+)?\s*%")  # a not-drifted page's reason gives the largest move it found
REASON_WORDS = 4  # an OWN_REASON decision's reason has at least this many words
SAME_REASON_AT_MOST = 3  # OWN_REASON decisions that may share one reason
NO_REASON_RE = re.compile(
    r"^\W*(?:not (?:yet )?(?:read|looked at|reviewed)|no time|out of time|later|left for later|"
    r"next (?:week|window|run)|deferred|todo|tbd)\b",
    re.IGNORECASE,
)


# What a needs-claim-no-test reason says, so that a later window or a person can take it up
OPEN_RE = re.compile(r"\bmeasure:\s*\S.*\bmissing:\s*\S", re.IGNORECASE)

# evidence.jsonl: a line for each candidate `second_look` names, decided any way, for any other called a serving-defect
# or no-general-lesson, and for any that changes the book:
# - `id`, `status`, and `quote`, words of its author's answer (of its own text when it has none); an answer of fewer
#   than QUOTE_WORDS words is quoted whole, with `context`, words of what it stands on (`linked`);
# - for one that `ABSTRACTED` leaves out: `condition` (when it goes wrong, or does not, as anyone can meet it),
#   `counter` (the case the condition does not cover) and `detect` (what shows it, and what does not);
# - for one that changes the book: `written`, its own words on the page (`check_written`). A corrected or qualified one
#   is a line of corrections.tsv, whose new text holds them; a retraction, whose new text is empty, gives `removed`,
#   words of the old one.
STATUSES = (
    "fixed",  # the pull request, or a commit it names, changed the kernel for it
    "refuted",  # the author showed that it goes wrong nowhere, or not for the reason given
    "live",  # a kernel serving today still has it: nothing of it reaches a page or the pull request
    "no-defect",  # it names none: a cost, a choice, a file's place
)
ABSTRACTED = ("already-in-book", "no-general-lesson")
QUOTE_WORDS = 6  # of an answer or a page, in a row: fewer are found by chance
# An answer that calls something fixed may leave another part: the words that say so
LEFT_RE = re.compile(
    r"\b(?:not (?:changed|fixed|done)|unchanged|left|leave|remains?|still|separate(?:ly)?|follow-up|out of scope|"
    r"later|pre-existing|open)\b",
    re.IGNORECASE,
)
BOOK_QUOTE_RE = re.compile(r'"([^"]+)"|“([^”]+)”')


def folded(text: str) -> str:
    """A text for finding a quote in it: no Markdown marks, one space, lower case."""
    return re.sub(r"\s+", " ", re.sub(r"[`*_>|\\]", "", text)).strip().lower()


def words(text: str) -> list[str]:
    """The words of a text as `folded` leaves it: a mark alone (`|`, `-`, `...`) is none."""
    return [word for word in folded(text).split() if any(char.isalnum() for char in word)]


def quotes(text: str, whole: str) -> bool:
    """Whether a text is a run of QUOTE_WORDS words or more of another, whole words at both ends."""
    if len(words(text)) < QUOTE_WORDS:
        return False
    return re.search(rf"(?<!\w){re.escape(folded(text))}(?!\w)", folded(whole)) is not None


def linked(row: dict) -> dict[str, str]:
    """What a short answer stands on, by name: the commits it names, or else the question it answers; for a short text
    with no answer, its pull request's title."""
    if answer(row):
        commits = {f"commit {sha}": message for sha, message in (row.get("commits") or {}).items()}
        return commits or {"the question": row["text"].partition(ANSWER)[0]}
    return {"its pull request's title": row.get("title") or ""}


def check_quote(row: dict, line: dict) -> str:
    """What is wrong with an evidence line's quote: words of the author's answer, or of a text with no answer."""
    quote, reply = str(line.get("quote") or ""), answer(row)
    whole, source = reply or row["text"], "its author's answer" if reply else "its text"
    if len(words(whole)) >= QUOTE_WORDS:
        good = quotes(quote, whole)
        return (
            ""
            if good
            else f"its quote is not {QUOTE_WORDS} words or more in a row of {source}: {quote[:80]!r}"
        )
    if not words(quote) or folded(quote).strip(" .!") != folded(whole).strip(" .!"):
        return f"{source} is short: quote all of it, {one_line(whole, 80)!r}, not {quote[:80]!r}"
    stands_on = {name: text for name, text in linked(row).items() if len(words(text)) >= QUOTE_WORDS}
    if stands_on and not any(quotes(str(line.get("context") or ""), text) for text in stands_on.values()):
        return (
            f"{source} is short, and is shown by what it stands on: give `context`, {QUOTE_WORDS} words or more in a "
            f"row of {' or '.join(stands_on)}"
        )
    return ""


def names_page(page: str) -> bool:
    """Whether a page column names a file inside the book that is a page: its rules (CONTRIBUTING.md) are none."""
    path = Path(page)
    return (
        path.suffix == ".md"
        and not path.is_absolute()
        and ".." not in path.parts
        and page != "CONTRIBUTING.md"
    )


def page_at(book: Path, page: str, base: str | None) -> str:
    """A page of the book, at `base` when given: what this change adds to it was not in the book already."""
    if base:
        return _git(book, "show", f"{base}:./{page}")
    path = book / page
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def check_coverage(reason: str, page: str, book: Path, base: str | None) -> str:
    """What is wrong with an already-in-book line: its reason quotes the page's words."""
    if not names_page(page):
        return f"{page} is no page of the book"
    given = [a or b for a, b in BOOK_QUOTE_RE.findall(reason)]
    if not given:
        return f'quote {page}\'s own words, {QUOTE_WORDS} or more, in "double quotes"'
    text = page_at(book, page, base)
    if not text:
        return f"{page} is no page of the book"
    if not any(quotes(quote, text) for quote in given):
        return f"{page} does not say {given[0][:80]!r} ({QUOTE_WORDS} words or more in a row)"
    return ""


def read_evidence(path: Path) -> tuple[dict[str, dict], list[str]]:
    """evidence.jsonl by candidate, and each of its lines that is no JSON object."""
    found, wrong = {}, []
    for n, text in enumerate(path.read_text(encoding="utf-8").splitlines() if path.is_file() else [], 1):
        try:
            line = json.loads(text) if text.strip() else {}
            found[line.get("id")] = line
        except (ValueError, AttributeError):
            wrong.append(f"evidence.jsonl line {n} is no JSON object: {text[:80]}")
    return found, wrong


def check_evidence(row: dict, decision: str, line: dict | None) -> list[str]:
    """What is wrong with the evidence of a candidate that bears on how a kernel is written."""
    if line is None:
        return [f"{decision} with no line in evidence.jsonl: a second look needs its status and a quote"]
    status, quote = line.get("status"), str(line.get("quote") or "")
    if status not in STATUSES:
        return [f"its status {status!r} is not one of {', '.join(STATUSES)}"]
    problem = check_quote(row, line)
    wrong = [problem] if problem else []
    if status == "live" and second_look(row) == "fixed" and not LEFT_RE.search(quote):
        wrong.append("its author's answer names a fix: quote what it leaves, or it is no live defect")
    if decision == "serving-defect" and status != "live":
        wrong.append(f"serving-defect and {status}: it is for a defect a kernel serving today still has")
    elif status == "live" and decision not in ("serving-defect", "already-in-book", *CHANGES):
        wrong.append(
            f"{decision} and live: a defect still live is a serving-defect, or its condition is in the book"
        )
    if decision in ABSTRACTED:
        short = [
            key
            for key in ("condition", "counter", "detect")
            if len(re.findall(r"\w+", str(line.get(key) or ""))) < REASON_WORDS
        ]
        if short:
            wrong.append(f"{decision}: its evidence gives no {', no '.join(short)}")
    return wrong


def look_report(rows: dict[str, dict], decided: dict[str, str], evidence: dict[str, dict]) -> str:
    """How the candidates that bear on how a kernel is written were decided, by what became of each."""
    looks = [
        ident
        for ident, row in rows.items()
        if ident in decided and (second_look(row) != "-" or ident in evidence)
    ]
    parts = []
    for status in STATUSES:
        how = Counter(decided[i] for i in looks if (evidence.get(i) or {}).get("status") == status)
        if how:
            parts.append(
                f"{status} {sum(how.values())} ({', '.join(f'{d} {n}' for d, n in how.most_common())})"
            )
    changed = sum(decided[ident] in CHANGES for ident in looks)
    return f"second look: {len(looks)} on how a kernel is written, {changed} decided to change the book: " + (
        "; ".join(parts) or "none"
    )


# How near the words a candidate wrote are to it: the share of their weight that its own text holds (a word weighs by
# how few of the candidates and pages have it), or a smaller share and its place among the window's candidates, those
# that hold as much counted before it. Set on 26 candidates of one window with their texts written by hand: all 26 pass,
# and about 4% of the pairs that do not belong together.
NEAR_SHARE, NEAR_TOP, NEAR_FLOOR = 0.4, 0.05, 0.25


def terms(text: str) -> set[str]:
    """The words of a text for comparing it with another, by their stems."""
    found = re.findall(r"[a-z][a-z0-9]+", text.lower().replace("_", " "))
    return {re.sub(r"(?:ing|ed|es|s)$", "", word) if len(word) > 4 else word for word in found}


def grounds(row: dict) -> str:
    """What a candidate says, for what may be learned from it: its text, and with a short one what it stands on, which
    is where the lesson of "Fixed in abc1234." is."""
    short = len(words(answer(row) or row["text"])) < QUOTE_WORDS
    return "\n\n".join([row["text"], *(linked(row).values() if short else [])])


def nearness(texts: dict[str, str], rows: dict[str, dict], book: Path) -> dict[str, tuple[float, int]]:
    """Per candidate the share of its written text's weight that it holds, and its place among `rows` by that share."""
    if not texts:
        return {}
    bags = {ident: terms(grounds(row)) for ident, row in rows.items()}
    pages = [path for path in book.rglob("*.md") if not any(part.startswith("cdna") for part in path.parts)]
    bodies = [*bags.values(), *(terms(path.read_text(encoding="utf-8", errors="replace")) for path in pages)]
    seen = Counter(word for body in bodies for word in body)

    def share(wanted: set[str], bag: set[str]) -> float:
        weigh = {word: math.log(1 + len(bodies) / max(1, seen[word])) for word in wanted}
        return sum(weigh[word] for word in wanted & bag) / (sum(weigh.values()) or 1)

    found = {}
    for ident, text in texts.items():
        shares = {other: share(terms(text), bag) for other, bag in bags.items()}
        found[ident] = shares[ident], sum(value >= shares[ident] for value in shares.values())
    return found


def is_page(book: Path, page: str) -> bool:
    return names_page(page) and (book / page).is_file()


def taken_rows(folder: Path, book: Path = SKILL_ROOT) -> list[dict]:
    """The candidates decided to change the book, each with its page, the words it says it wrote and how near they are
    to it: what `written` holds against the change, and the update after a GPU check again."""
    rows = week_rows(folder)
    evidence, _ = read_evidence(folder / "evidence.jsonl")
    chosen = [
        (fields[0], fields[1], fields[2])
        for _, fields in decision_lines(folder / "decisions.tsv")
        if len(fields) == 4 and fields[1] in CHANGES and fields[0] in rows
    ]
    given = {ident: evidence.get(ident) or {} for ident, _, _ in chosen}
    texts = {ident: str(line.get("written") or "") for ident, line in given.items()}
    fixes = [line.split("\t") for line in read_lines(folder / "corrections.tsv") if line.count("\t") == 3]
    near = nearness({ident: text for ident, text in texts.items() if text}, rows, book)
    return [
        {
            "id": ident,
            "where": rows[ident]["where"],
            "decision": decision,
            "page": page,
            "written": texts[ident],
            "removed": str(given[ident].get("removed") or ""),
            "old": old_text(fixes, page, texts[ident], str(given[ident].get("removed") or "")),
            "near": near.get(ident),
            "of": len(rows),
        }
        for ident, decision, page in chosen
    ]


CORRECTIONS = ("corrected", "qualified")  # the decisions that change what a page says, not add to it


def read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines() if path.is_file() else []


def old_text(fixes: list[list[str]], page: str, text: str, removed: str) -> str | None:
    """What a correction replaced, by the corrections table: the old text of the line of that page whose new text holds
    the words written, or, when it writes none, of the retraction whose old text holds those removed."""
    for where, _, old, new in fixes:
        if where == page and (
            holds(new, text) if text else removed and not new.strip() and holds(old, removed)
        ):
            return old
    return None


def far_from(row: dict) -> str:
    """What is wrong with the words a candidate says it wrote when they are about something else."""
    if row["near"] is None:
        return ""
    share, place = row["near"]
    if share >= NEAR_SHARE or (share >= NEAR_FLOOR and place <= NEAR_TOP * row["of"]):
        return ""
    return (
        f"what it wrote is not about it: it holds {share:.0%} of those words' weight, and {place - 1} of the "
        f"{row['of']} candidates hold as much. Name its own sentence, in its terms: {row['written'][:80]!r}"
    )


def page_words(book: Path, page: str, base: str) -> list[tuple[str, str]]:
    """The words of a page's change since `base`, each kept (` `), added (`+`) or removed (`-`), in their order; empty
    when the change left the page alone. By git's word diff: a line wrapped anew adds nothing."""
    diff = _git(
        book, "diff", "--no-ext-diff", "--no-color", "--no-renames", "--word-diff=porcelain",
        "--word-diff-regex=[^[:space:]]+", "-U1000000", base, "--", page,
    )  # fmt: skip
    found = []
    for line in diff.partition("\n@@")[2].splitlines()[1:]:
        if line[:1] in (" ", "+", "-"):
            found += [(word, line[0]) for word in run_of(line[1:])]
    return found


def bare(word: str) -> str:
    """A word with no mark at its ends, which a quote may leave out."""
    return word.strip(".,;:!?()\"'“”‘’")


def run_of(text: str) -> list[str]:
    """A text as the run of words it is looked for by."""
    return [word for word in map(bare, folded(text).split()) if word]


def holds(whole: str, text: str) -> bool:
    """Whether a text's words are a run of another's."""
    return within(joined(whole), text)


def joined(text: str) -> str:
    return f" {' '.join(run_of(text))} "


def within(run: str, text: str) -> bool:
    """`holds`, of a whole `joined` already."""
    return bool(run_of(text)) and joined(text) in run


@functools.cache
def base_pages(book: Path, base: str) -> dict[str, str]:
    """The book's pages at a commit, each `joined`, but the ISA's transcriptions."""
    names = _git(book, "ls-tree", "-r", "--name-only", base, "--", ".").splitlines()
    names = [name for name in names if name.endswith(".md") and "/cdna" not in name]
    asked = "".join(f"{base}:./{name}\n" for name in names).encode()
    out = subprocess.run(
        ["git", "-C", str(book), "cat-file", "--batch"], input=asked, capture_output=True
    ).stdout
    pages = {}
    for name in names:
        head, _, out = out.partition(b"\n")
        size = int(head.split()[-1])
        pages[name], out = joined(out[:size].decode("utf-8", "replace")), out[size + 1 :]
    return pages


ADDED_WORDS = 4  # of the words a new statement has, those the change added, at least, and half of them


def edits(change: list[tuple[str, str]], start: int, end: int, old: str | None) -> bool:
    """Whether a run of a change's words is an old statement changed in place: it keeps or replaces more of it than it
    drops, and what stood there is the correction's old text, when that is known."""
    while start and change[start - 1][1] == "-":
        start -= 1
    while end < len(change) and change[end][1] == "-":
        end += 1
    marks = Counter(mark for _, mark in change[start:end])
    if not marks["+"] + marks["-"] or not marks[" "] or marks["-"] > marks[" "] + marks["+"]:
        return False
    before = Counter(word for word, mark in change[start:end] if mark != "+")
    return old is None or 2 * (before & Counter(run_of(old))).total() >= before.total()


def check_written(
    text: str, page: str, book: Path, base: str, corrects: bool = False, old: str | None = None
) -> str:
    """What is wrong with the words a candidate says it wrote on a page, against the book at `base` and the change. A
    new statement is one no page made, in words the change added; one that `corrects` the page may keep most of the
    `old` one's, which the change has then altered in place."""
    wanted = run_of(text)
    if len(words(text)) < QUOTE_WORDS:
        return (
            f"it names no words it wrote: `written` in its evidence, {QUOTE_WORDS} or more in a row on {page}"
        )
    if not is_page(book, page):
        return f"{page} is no page of the book"
    found = page_words(book, page, base)
    if not found:
        return f"the change leaves {page} as it was"
    now = [n for n, (_, mark) in enumerate(found) if mark != "-"]
    said = [found[n][0] for n in now]
    at = [n for n in range(len(now) - len(wanted) + 1) if said[n : n + len(wanted)] == wanted]
    if not at:
        return f"{page} does not say {text[:80]!r}"
    pages = base_pages(book, base)
    if within(pages.get(page, ""), text):
        return f"{page} said it before: {text[:80]!r}"
    # a correction may bring a page in line with another; a new statement is one the book did not make
    elsewhere = [] if corrects else [other for other, body in pages.items() if within(body, text)]
    if elsewhere:
        return f"{elsewhere[0]} said it before: {text[:80]!r}"
    added = [sum(found[n][1] == "+" for n in now[start : start + len(wanted)]) for start in at]
    if max(added) >= max(ADDED_WORDS, len(wanted) / 2):
        return ""
    if corrects and any(edits(found, now[start], now[start + len(wanted) - 1] + 1, old) for start in at):
        return ""
    return (
        f"the change added {max(added)} of these {len(wanted)} words, which is no new statement"
        + (", nor its correction in place" if corrects else "; a changed one is corrected or qualified")
        + f": {text[:80]!r}"
    )


def check_change(row: dict, text: str, book: Path, base: str) -> str:
    """What is wrong with what a candidate says it changed: words it wrote, or, for a retraction, words it removed."""
    page, old = row["page"], row.get("old")
    corrects = row["decision"] in CORRECTIONS
    if text or not (corrects and old and row.get("removed")):
        return check_written(text, page, book, base, corrects, old)
    if not is_page(book, page):
        return f"{page} is no page of the book"
    if not within(base_pages(book, base).get(page, ""), old):
        return f"{page} did not say what it retracts: {old[:80]!r}"
    return (
        f"{page} still says what it retracts: {old[:80]!r}" if holds(page_at(book, page, None), old) else ""
    )


def body_problems(output: Path, head: str, update: bool, moved: bool) -> list[str]:
    """What is wrong with the body the agent gives the pull request (`output`, its agent_output.json): it holds the
    count `head` and no other. An update that took something back or wrote it anew (`moved`) gives one."""
    kind = "update_pull_request" if update else "create_pull_request"
    items = json.loads(output.read_text(encoding="utf-8")).get("items") or []
    given = [
        item for item in items if isinstance(item, dict) and item.get("type") == kind and item.get("body")
    ]
    if not given and (moved or not update):
        return [f"no {kind} gives a body, and the pull request's would not hold this count: {head}"]
    wrong = []
    for item in given:
        counts = [line for line in str(item["body"]).splitlines() if re.search(r"\blearned: \d", line)]
        if item.get("operation") not in (None, "replace"):
            wrong.append(
                f"{kind} adds to the old body ({item['operation']}), with its count: replace it whole"
            )
        elif not counts or not all(head in line for line in counts):
            wrong.append(f"{kind}'s body does not hold this count, and it alone: {head}")
    return wrong


def read_claims(manifest: Path | None) -> list[dict]:
    try:
        claims = json.loads(manifest.read_text(encoding="utf-8")).get("claims") if manifest else []
    except (OSError, ValueError, AttributeError):
        return []
    return [claim for claim in claims if isinstance(claim, dict)] if isinstance(claims, list) else []


def written(
    rows: list[dict],
    book: Path,
    base: str,
    results: Path | None = None,
    rewritten: dict | None = None,
    output: Path | None = None,
) -> tuple[list[str], list[str]]:
    """Each candidate decided to change the book against the change itself: a line that counts them apart, one a
    candidate, and what is wrong. With `results` (the GPU check's folder), after its update: one no longer written was
    taken back, which a claim that names it and did not pass explains; `rewritten` has the words of those the update
    wrote anew. With `output`, the body the agent gives holds the count."""
    statuses, failing = {}, False
    if results is not None:
        checked = json.loads((results / "results.json").read_text(encoding="utf-8")).get("claims") or {}
        for claim in read_claims(results / "manifest.json"):
            status = (checked.get(claim.get("id")) or {}).get("status", "NOT_RUN")
            failing |= status != "PASS"
            for ident in sources(claim):
                statuses.setdefault(ident, []).append((claim.get("id"), status))
    became, wrong, lines, texts = Counter(), [], [], set()
    for row in rows:
        ident, page = row["id"], row["page"]
        anew = (rewritten or {}).get(ident)
        text = anew or row["written"]
        problem = check_change(row, text, book, base)
        if anew and not problem and len(terms(anew) & terms(row["written"])) < NEAR_SHARE * len(terms(anew)):
            problem = f"what the update wrote anew is not that lesson: {anew[:80]!r}"
        failed = [f"{claim} {status}" for claim, status in statuses.get(ident, []) if status != "PASS"]
        if not problem:
            state = "rewritten" if anew else "written"
            texts.add((page, folded(text or row["removed"])))
        elif results is not None and failed and not anew:
            state, problem = "taken back", ""
        else:
            state = "not written"
        became[state] += 1
        if problem:
            why = "" if results is None else "; no claim that names it failed, so it stays"
            wrong.append(f"{ident} ({row['decision']}, {page}): {problem}{why}")
        lines.append(
            f"- {ident} {row['decision']} {page}: {state}" + (f" ({', '.join(failed)})" if failed else "")
        )
    on = len({page for page, _ in texts})
    counts = [f"{became['written']} written"]
    counts += (
        [f"{became['rewritten']} rewritten", f"{became['taken back']} taken back"]
        if results is not None
        else []
    )
    counts += [f"{became['not written']} not written"]
    head = f"learned: {len(rows)} candidates decided to change the book: {', '.join(counts)}; {len(texts)} texts on {on} pages"
    if output is not None:
        # a claim that failed took its text back or had it written anew, an old page's as much as a lesson's
        moved = failing or bool(became["rewritten"] + became["taken back"])
        wrong += body_problems(output, head, results is not None, moved)
    return [head, *lines], wrong


def claim_problems(
    claims: list[dict], decided: dict[str, tuple[str, str]], rows: dict[str, dict]
) -> list[str]:
    """What is wrong with where the claims come from: each names in `candidates` what it was written for, decided to
    change the book on a page the claim is about, and a claim taken up from an earlier window has one again."""
    wrong, named = [], set()
    for claim in claims:
        ident, sources = claim.get("id"), claim.get("candidates")
        if (
            not isinstance(sources, list)
            or not sources
            or not all(isinstance(source, str) for source in sources)
        ):
            wrong.append(
                f"claim {ident}: `candidates` names none of todo.tsv or drift.tsv it was written for"
            )
            continue
        named |= set(sources)
        pages = {claim.get("page")} | {
            c.get("page") for c in claim.get("copies") or [] if isinstance(c, dict)
        }
        for source in sources:
            decision, page = decided.get(source, ("not decided", ""))
            if decision not in CHANGES:
                wrong.append(f"claim {ident}: {source} is {decision}: a claim is for what changes the book")
            elif source in rows and page not in pages:
                wrong.append(f"claim {ident}: {source} changes {page}, which the claim is not about")
    for source, (decision, _) in decided.items():
        if (
            rows.get(source, NO_ROW)["kind"] == "unmeasured-claim"
            and decision in CHANGES
            and source not in named
        ):
            wrong.append(
                f"{source} is a claim no GPU measured: it changes the book only with a claim that names it"
            )
    return wrong


def refresh_claims(manifest: Path) -> dict[tuple[str, str], list[str]]:
    """Per (page, kernel folder) the ids of the validate claims that measure that folder and change that page (in
    the claim or a copy of it)."""
    try:
        claims = json.loads(manifest.read_text(encoding="utf-8")).get("claims") if manifest.is_file() else []
    except ValueError:
        claims = []
    found: dict[tuple[str, str], list[str]] = defaultdict(list)
    for claim in claims if isinstance(claims, list) else []:
        test = claim.get("test") if isinstance(claim, dict) else None
        if (
            not isinstance(test, dict)
            or test.get("kind") != "validate"
            or not isinstance(test.get("under"), str)
        ):
            continue
        pages = {claim.get("page")} | {
            copy.get("page") for copy in claim.get("copies") or [] if isinstance(copy, dict)
        }
        for page in pages - {None}:
            found[(page, test["under"].rstrip("/"))].append(str(claim.get("id")))
    return found


def refresh_problems(
    n: int, ident: str, named: str, page: str, claims: dict, cases: Path | None
) -> list[str]:
    """What is wrong with a refreshed page's line `n`: the kernel folders it names (`named`), the folders its page
    maps, and the claims that measure each."""
    folders = [folder.strip().rstrip("/") for folder in named.split(",") if folder.strip() not in ("", "-")]
    if not folders:
        return [f"line {n}: {ident} is refreshed: name in its page column the kernel folders it refreshed"]
    mapped = set(mapped_folders(cases, page)) if cases is not None else None
    problems = []
    for folder in folders:
        if mapped is not None and folder not in mapped:
            problems.append(f"line {n}: {ident}: {folder} is no kernel folder {page} maps")
        elif not claims.get((page, folder)):
            problems.append(f"line {n}: {ident}: no validate claim measures {folder} on {page}")
    return problems


def decision_lines(path: Path) -> list[tuple[int, list[str]]]:
    """decisions.tsv's lines but blank ones, comments and a header: each one's number and its fields, stripped."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    return [
        (n, [field.strip() for field in line.split("\t", 3)])
        for n, line in enumerate(lines, 1)
        if line.strip() and not line.startswith(("#", "id\t"))
    ]


NO_ROW = {"kind": "", "text": ""}  # a candidate whose text is not at hand


def check_decisions(
    folder: Path,
    opened: bool = True,
    manifest: Path | None = None,
    cases: Path | None = None,
    book: Path = SKILL_ROOT,
    base: str | None = None,
    drift: bool = True,
) -> tuple[list[str], list[str]]:
    """What decisions.tsv decided, as counts, and what is wrong with it against todo.tsv and drift.tsv; with
    `opened` false (no pull request was opened), a decision that changes the book is wrong too. With `manifest`, a
    refreshed page names the kernel folders it refreshed (its page column, comma-separated), each a folder the page
    maps (`cases`, the mapping files, when given) and measured by a validate claim on that page. `book` at `base` is
    what an already-in-book reason quotes; with `drift` false the drifted pages are not due yet. What a candidate that
    changes the book wrote is held against the change by `written`; here its page is one of the book, and the words it
    names are about it."""
    candidates = {row["id"]: row for row in read_tsv(folder / "todo.tsv")}
    pages = {row["id"]: row for row in read_tsv(folder / "drift.tsv")}
    claims = refresh_claims(manifest) if manifest is not None else {}
    rows = {ident: row for ident, row in week_rows(folder).items() if ident in candidates}
    evidence, wrong = read_evidence(folder / "evidence.jsonl")
    decided, on_page, reasons = {}, {}, defaultdict(list)
    for n, fields in decision_lines(folder / "decisions.tsv"):
        if len(fields) < 4:
            wrong.append(
                f"line {n}: not four tab-separated fields (id, decision, page, reason): {' '.join(fields)[:100]}"
            )
            continue
        ident, decision, page, reason = fields
        if ident in decided:
            wrong.append(f"line {n}: {ident} is decided twice")
            continue
        allowed = CANDIDATE_DECISIONS if ident in candidates else DRIFT_DECISIONS if ident in pages else None
        if allowed is None:
            wrong.append(f"line {n}: {ident} is no candidate of todo.tsv and no page of drift.tsv")
            continue
        decided[ident], on_page[ident] = decision, page
        if decision not in allowed:
            wrong.append(f"line {n}: {ident}: {decision!r} is not one of {', '.join(allowed)}")
        elif decision in ON_A_PAGE and ident in candidates and page in ("", "-"):
            wrong.append(f"line {n}: {ident} is {decision}: name the page")
        elif decision in CHANGES and ident in candidates and not is_page(book, page):
            wrong.append(f"line {n}: {ident} is {decision}: {page} is no page of the book")
        elif decision == "already-in-book":
            problem = check_coverage(reason, page, book, base)
            if problem:
                wrong.append(f"line {n}: {ident} is already-in-book: {problem}")
        elif decision == "needs-claim-no-test" and not OPEN_RE.search(reason):
            wrong.append(
                f"line {n}: {ident} is needs-claim-no-test: its reason says `measure: <what> missing: <what>`"
            )
        elif decision == "not-drifted" and not MOVE_RE.search(reason):
            wrong.append(f"line {n}: {ident} is not-drifted: give the largest move it found, in %")
        elif decision == "refreshed" and manifest is not None:
            wrong += refresh_problems(n, ident, page, pages[ident]["page"], claims, cases)
        elif decision == "old-stack" and pages[ident]["stack"] == "new":
            wrong.append(
                f"line {n}: {ident}: main stored its kernels' values again after the stack last changed"
            )
        elif decision == "old-stack" and pages[ident]["stack"] != "old":
            wrong.append(
                f"line {n}: {ident}: drift.tsv does not know its stack: old-stack is for a page it calls old"
            )
        if not reason:
            wrong.append(f"line {n}: {ident} gives no reason")
        elif decision in OWN_REASON:
            if len(re.findall(r"\w+", reason)) < REASON_WORDS or NO_REASON_RE.search(reason):
                wrong.append(f"line {n}: {ident} is {decision} with no reason of its own: {reason!r}")
            reasons[re.sub(r"\W+", " ", reason).strip().lower()].append(ident)
        looked = second_look(rows.get(ident, NO_ROW)) != "-" or decision in (
            "serving-defect",
            "no-general-lesson",
        )
        if looked and ident in rows and decision in CANDIDATE_DECISIONS and decision != "deferred":
            problems = check_evidence(rows[ident], decision, evidence.get(ident))
            wrong += [f"line {n}: {ident}: {problem}" for problem in problems]
    missing = [ident for ident in candidates if ident not in decided]
    if missing:
        wrong.append(
            f"{len(missing)} of the {len(candidates)} candidates have no decision: {', '.join(missing[:8])}"
            + (" …" if len(missing) > 8 else "")
        )
    deferred = sum(decided.get(ident) == "deferred" for ident in candidates)
    if deferred > max(1, DEFERRED_SHARE * len(candidates)):
        wrong.append(
            f"{deferred} of the {len(candidates)} candidates are deferred: at most {DEFERRED_SHARE:.0%}"
        )
    for row in taken_rows(folder, book):
        if row["id"] not in candidates:
            continue
        problem = far_from(row)
        if row["decision"] in CORRECTIONS and (row["written"] or row["removed"]) and row["old"] is None:
            problem = problem or f"no line of corrections.tsv on {row['page']} has those words"
        if problem:
            wrong.append(f"{row['id']} is {row['decision']}: {problem}")
    if manifest is not None:
        made = {ident: (decision, on_page[ident]) for ident, decision in decided.items()}
        wrong += claim_problems(read_claims(manifest), made, rows)
    for reason, idents in reasons.items():
        if len(idents) > SAME_REASON_AT_MOST:
            wrong.append(f"{len(idents)} decisions share one reason ({reason!r}): each gives its own")
    # the pages to take, in drift.tsv's order: not old, and none an earlier run found nothing to refresh on
    order = [
        ident for ident, row in pages.items() if row["stack"] != "old" and row.get("reviewed", "-") == "-"
    ]
    due = min(DRIFT_PAGES, len(order))
    taken = sum(decided.get(ident) not in (None, "deferred", "old-stack") for ident in pages)
    refreshed = sum(decided.get(ident) == "refreshed" for ident in pages)
    skipped, counted = [], 0
    for ident in order:
        if counted >= due:
            break
        if decided.get(ident) == "refreshed":
            counted += 1
        elif decided.get(ident) in (None, "deferred"):
            skipped.append(ident)
    if skipped and drift:
        wrong.append(
            f"{refreshed} drifted pages refreshed, {due} due: take pages from the top of drift.tsv until {due} are "
            f"refreshed or none is left; before them, {', '.join(skipped[:6])}"
            + (" …" if len(skipped) > 6 else "")
            + f" ({len(skipped)}) have no decision"
        )
    if not opened and any(decision in CHANGES for decision in decided.values()):
        wrong.append("the decisions change the book and no pull request was opened")
    counts = Counter(decided[ident] for ident in candidates if ident in decided)
    drift_counts = Counter(decided[ident] for ident in pages if ident in decided)
    report = [
        f"candidates: {len(candidates)}, decided {sum(counts.values())}: "
        + (", ".join(f"{decision} {n}" for decision, n in counts.most_common()) or "none"),
        look_report(rows, decided, evidence),
        f"drifted pages: {len(pages)}, {due} due, {taken} taken, {refreshed} refreshed: "
        + (", ".join(f"{decision} {n}" for decision, n in drift_counts.most_common()) or "none"),
    ]
    return report, wrong


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(f"{len(rows)} candidates -> {path} ({dict(Counter(row['kind'] for row in rows))})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    prs = sub.add_parser("prs", help="the merged pull requests of a window")
    prs.add_argument("--since", required=True, help="merged on or after this day (YYYY-MM-DD)")
    prs.add_argument("--until", help="merged on or before this day")
    prs.add_argument("--repo", help="owner/name (default: the repository of --repo-dir, as gh sees it)")
    prs.add_argument(
        "--repo-dir", type=Path, default=SKILL_ROOT, help="a checkout with main, for the follow-ups"
    )
    prs.add_argument(
        "--base", default="main", help="the branch the pull requests were merged into (default: main)"
    )
    prs.add_argument("--under", help="read only the pull requests that changed a file under this folder")
    prs.add_argument("--ledger", type=Path, help="skip the pull requests listed here, and add those read")
    prs.add_argument("--out", type=Path, required=True)
    forge = sub.add_parser("forge", help="forge-loop campaigns' records")
    forge.add_argument("campaigns", nargs="+", type=Path)
    forge.add_argument("--out", type=Path, required=True)
    drift = sub.add_parser("drift", help="the case pages book_case_kernels.py reports drifted, one a line")
    drift.add_argument("report", type=Path, help="book_case_kernels.py's output")
    drift.add_argument(
        "--repo-dir", type=Path, default=SKILL_ROOT, help="the checkout the report was made of"
    )
    drift.add_argument(
        "--cases", type=Path, required=True, help="the case pages' mapping files to kernel folders"
    )
    drift.add_argument(
        "--stack",
        required=True,
        help="the file that pins the stack main measures on, from the checkout's top",
    )
    drift.add_argument(
        "--reviewed",
        type=Path,
        help="an earlier run's drift.tsv and decisions.tsv: a page it found nothing to refresh on, with the same "
        "drift, is taken last",
    )
    drift.add_argument("--out", type=Path, required=True)
    car = sub.add_parser("carry", help="what an earlier window left open, for this one to decide")
    car.add_argument("folder", type=Path, help="the earlier opening run's decisions (open.jsonl beside them)")
    car.add_argument("--results", type=Path, help="its GPU check's results.json and manifest.json")
    car.add_argument("--out", type=Path, required=True)
    dig = sub.add_parser("digest", help="the candidates to decide, by pull request, and todo.tsv")
    dig.add_argument("folder", type=Path)
    dec = sub.add_parser("decisions", help="check decisions.tsv against todo.tsv and drift.tsv")
    dec.add_argument("folder", type=Path)
    dec.add_argument(
        "--no-pull-request",
        action="store_true",
        help="no pull request was opened: no decision may change the book",
    )
    dec.add_argument(
        "--manifest", type=Path, help="the claims: each refreshed kernel folder has one on its page"
    )
    dec.add_argument("--cases", type=Path, help="the case pages' mapping files, for the folders a page maps")
    dec.add_argument(
        "--book", type=Path, default=SKILL_ROOT, help="the book an already-in-book reason quotes"
    )
    dec.add_argument("--base", help="the commit the book is read at: before this change")
    dec.add_argument(
        "--candidates-only",
        action="store_true",
        help="the drifted pages are not due yet: check the candidates",
    )
    dec.add_argument(
        "--open", type=Path, help="write the candidates left open here, for a later window's `carry`"
    )
    dec.add_argument(
        "--taken", type=Path, help="write the candidates decided to change the book here, for `written`"
    )
    wri = sub.add_parser(
        "written", help="each candidate decided to change the book against the change itself"
    )
    wri.add_argument("taken", type=Path, help="what `decisions --taken` wrote")
    wri.add_argument("--base", required=True, help="the commit the change starts from")
    wri.add_argument(
        "--agent-output", type=Path, help="agent_output.json: the body the agent gives holds the count"
    )
    wri.add_argument("--book", type=Path, default=SKILL_ROOT, help="the book with the change applied")
    wri.add_argument(
        "--results", type=Path, help="after the update: the GPU check's results.json and manifest.json"
    )
    wri.add_argument(
        "--rewritten", type=Path, help="JSON lines of `id` and `written`: what the update wrote anew"
    )
    args = parser.parse_args(argv)
    if args.cmd == "prs":
        if not args.repo:
            args.repo = gh_json("repo", "view", "--json", "nameWithOwner", cwd=args.repo_dir)["nameWithOwner"]
        try:
            rows, read = collect_prs(
                args.since, args.until, args.repo, args.repo_dir, args.ledger, args.base, args.under
            )
        except WindowTooFull as error:
            print(f"book_weekly.py prs: {error}", file=sys.stderr)
            return 1
        out = args.out / "prs.jsonl"
        if args.ledger:
            # the pull requests the ledger skips keep the candidates an earlier run wrote here
            kept = {row["id"]: row for row in _json_lines(out)}
            rows = list({**kept, **{row["id"]: row for row in rows}}.values())
        write_rows(out, rows)
        window = {"since": args.since, "until": args.until, "prs": read}
        (args.out / "window.json").write_text(json.dumps(window, indent=1) + "\n", encoding="utf-8")
        print(
            f"{len(read)} pull requests merged {args.since} to {args.until or 'now'}: "
            f"{sum(not entry['skip'] for entry in read)} read, {sum(bool(entry['skip']) for entry in read)} "
            "listed only"
        )
        if args.ledger and read:
            with args.ledger.open("a", encoding="utf-8") as handle:
                handle.writelines(json.dumps(entry) + "\n" for entry in read)
    elif args.cmd == "forge":
        write_rows(args.out / "forge.jsonl", collect_forge(args.campaigns))
    elif args.cmd == "drift":
        top = Path(_git(args.repo_dir, "rev-parse", "--show-toplevel") or args.repo_dir)
        try:
            pages = drifted_pages(
                args.report.read_text(encoding="utf-8"),
                top,
                args.cases,
                args.stack,
                reviewed_before(args.reviewed),
            )
        except ReportCut as error:
            print(f"book_weekly.py drift: {error}", file=sys.stderr)
            return 1
        write_tsv(args.out / "drift.tsv", DRIFT_COLUMNS, pages)
        stacks = Counter(page["stack"] for page in pages)
        print(
            f"{len(pages)} case pages drifted ({sum(page['lines'] for page in pages)} lines, "
            f"{sum(page['pairs'] for page in pages)} pairs): {stacks['new']} measured again since the stack "
            f"changed, {stacks['old']} not, {stacks['-']} resolving to no kernel definition; "
            f"{sum(page['reviewed'] != '-' for page in pages)} found with nothing to refresh before, the same drift, "
            f"taken last -> {args.out / 'drift.tsv'}"
        )
    elif args.cmd == "carry":
        write_rows(args.out / "carried.jsonl", carry(args.folder, args.results))
    elif args.cmd == "written":
        anew = (
            {row.get("id"): row.get("written") for row in _json_lines(args.rewritten)}
            if args.rewritten
            else {}
        )
        report, wrong = written(
            _json_lines(args.taken), args.book, args.base, args.results, anew, args.agent_output
        )
        print("\n".join(report))
        for line in wrong:
            print(f"WRITTEN: {line}")
        return 1 if wrong else 0
    elif args.cmd == "digest":
        text, table = digest(args.folder)
        (args.folder / "digest.md").write_text(text, encoding="utf-8")
        (args.folder / "digest").mkdir(exist_ok=True)
        for name, part in split_digest(text).items():
            (args.folder / "digest" / name).write_text(part, encoding="utf-8")
        write_tsv(args.folder / "todo.tsv", TODO_COLUMNS, table)
        print(text.split("\n\n## ", 1)[0])
    else:
        report, wrong = check_decisions(
            args.folder,
            not args.no_pull_request,
            args.manifest,
            args.cases,
            args.book,
            args.base,
            not args.candidates_only,
        )
        print("\n".join(report))
        if args.open:
            write_rows(args.open, left_open(args.folder))
        if args.taken:
            rows = taken_rows(args.folder, args.book)
            args.taken.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
            )
        for line in wrong:
            print(f"DECISIONS: {line}")
        return 1 if wrong else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
