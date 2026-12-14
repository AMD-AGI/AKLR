#!/usr/bin/env python3
"""Gather what a week taught, for the week's change to this book: the candidates a person or an agent then decides,
one by one.

Three sources. The first two are written as JSON lines of candidates (`source`, `kind`, `where`, `text`, `signals`,
`state`, `id`):

- `prs`: the pull requests merged into the repository's main in a window, read through `gh` (GET only), searched
  as one range (`merged:<since>..<until>`: two `merged:` qualifiers are either one, not both, in GitHub's older
  search) and kept by their merge day, whatever gh returned; a window of `PR_LIMIT` or more is refused rather than
  read in part. A pull request is read whole unless it is the measurement bot's (its numbers reach the book through
  `drift`) or, with `--under`, it changed no file under that folder (the kernels'); those are only listed, with why
  (`window.json`). From each one read: the sections of its description (Tradeoffs, Not run, Risk, Tried and left
  out, Known limits, Review fixes); its inline review threads with the author's reply, classed as accepted ("Fixed
  in", "Confirmed", ...), declined ("Kept", "Pre-existing", ...), replied or unanswered; its own fix and revert
  commits (squashed away on main, kept on the pull request); and the later commits on main that fix or revert the
  files it changed under `--under`, found by the files, since a follow-up rarely names the pull request it fixes,
  once however many of the window's pull requests it follows (`follows`). A candidate the week does not decide
  says why in `skip`: a section other than Tradeoffs, Known limits and Tried and left out; a thread its author did
  not answer, or on a file outside `--under`; a housekeeping fix commit, or one an accepted thread the week decides
  names; a commit, by its SHA, an earlier pull request of the window carries too (one stacked on it), when nothing
  else skips it; a later change, not a revert, to the files of more than `FOLLOWED_AT_MOST` of the window's pull
  requests. A revert, the pull request's own or a later one on main, is always decided, once. Each carries its pull
  request's merge time (`merged`). A pull request's files are gh's first 100 and, past those, GitHub's whole list,
  paged (up to its 3000), however the pull request was merged.
- `forge`: forge-loop campaigns' records. Each round's NEGATIVES, HELD-FIXED and DISPROOF lines; the planning
  agent's `KB: no-match` questions; directions kept with a gain, and directions whose expected gain was far from
  what was measured; operator messages (forge-say); the validator's findings and demotions
  (`$RUN/*_validate/*/report.json`); lanes dropped from a fan-out round; why a campaign stopped (`run_terminated`,
  `STOP_REASON` of node_forge.sh); and each failing tool command, with the book page that already names its error,
  when one does (a page that exists and still did not help). A campaign is named by its folder, its task folder
  `$RUN`, its workspace or its forge_experiments/.
- `drift`: the case pages whose Evidence pairs `book_case_kernels.py` reports as no longer stored with their
  kernels (its DRIFT lines), one a line in `drift.tsv`: the page, the Evidence lines and pairs that drifted, and
  `stack`: `new` when a kernel folder the page maps (`--cases`, the mapping files) changed on the checkout's HEAD
  after the file that pins the stack (`--stack`) last did (it was measured again on today's stack), `old` when none
  did.

`digest` writes the candidates to decide, by pull request with their texts (`digest.md`), and one a line
(`todo.tsv`); `decisions` checks the table of decisions an agent or a person writes against them
(`decisions.tsv`: `<id> <decision> <page or -> <reason>`, tab-separated): every candidate decided, at most
`DEFERRED_SHARE` of them deferred, each with a reason of its own, and drifted pages taken from the top until
`DRIFT_PAGES` are refreshed or none is left; with `--manifest` (the claims), each refreshed page names its kernel
folders and each has a claim of its own.

    python maintenance/book_weekly.py prs --since 2026-12-03 --until 2026-12-09 --out week/   # prs.jsonl, window.json
    python maintenance/book_weekly.py forge <campaign> ... --out week/            # writes week/forge.jsonl
    python .../book_case_kernels.py > week/drift.txt                              # the case mappings' report
    python maintenance/book_weekly.py drift week/drift.txt --cases <mappings> --stack <file> --out week/
    python maintenance/book_weekly.py digest week/ --since 2026-12-03 --until 2026-12-09   # digest.md, todo.tsv
    python maintenance/book_weekly.py decisions week/                             # checks week/decisions.tsv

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
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from book_gaps import campaign_name, experiments_dir, lessons

SKILL_ROOT = Path(__file__).resolve().parent.parent

BODY_SECTION_RE = re.compile(
    r"^(#{2,4})\s*(Tradeoffs?|Not run|Risks?|Tried and left out|Known limits?|Limitations|Review fixes|"
    r"Review follow-ups?)\b.*$",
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
# The sections of a description the week decides: what a change gave up. "Not run", "Risk" and the review sections
# say what was tested and how review went, which the threads themselves carry.
READ_SECTIONS = ("tradeoff", "known limit", "limitation", "tried and left out")
HOUSEKEEPING_RE = re.compile(
    r"^(?:style|chore|ci|tests?|docs|build|merge)\b|\b(?:lint|formatting|typos?|ruff|pre-commit|rebased?)\b",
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
    """Each section of a description the pattern names, to the next heading of its level or above: its own
    subsections stay in it."""
    out = []
    for match in BODY_SECTION_RE.finditer(body or ""):
        rest = body[match.end() :]
        nxt = re.search(rf"^#{{1,{len(match.group(1))}}}\s", rest, re.MULTILINE)
        out.append((match.group(2), rest[: nxt.start() if nxt else len(rest)].strip()))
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
    mine = [r for r in replies if (r.get("user") or {}).get("login") == author]
    if not mine:
        return "unanswered", ""
    text = mine[0].get("body") or ""
    if ACCEPTED_RE.search(text):
        return "accepted", text
    if DECLINED_RE.search(text):
        return "declined", text
    return "replied", text


def follow_ups(repo_dir: Path, merged_at: str, files: list[str], number: int) -> list[tuple[str, str]]:
    """Commits on main after the merge that fix or revert a file the pull request changed: (sha, message)."""
    if not files:
        return []
    # the pull request's paths are the repository's: run git from its top
    top = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "--show-toplevel"], capture_output=True, text=True
    )
    repo_dir = Path(top.stdout.strip() or repo_dir)
    out = subprocess.run(
        [
            "git",
            "-C",
            str(repo_dir),
            "log",
            main_ref(repo_dir),
            f"--since={merged_at}",
            "--format=%H%x1f%B%x1e",
            "--",
            *files[:200],
        ],
        capture_output=True,
        text=True,
    ).stdout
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
    """The files a merged pull request changed: gh's list, or once it holds GH_FILES, GitHub's whole list, paged
    (at most 3000). The commit on main does not give them: a merge commit's diff-tree lists nothing, and a rebased
    pull request's last commit only its own files."""
    files = [f["path"] for f in pr.get("files") or []]
    if len(files) < GH_FILES:
        return files
    return [f["filename"] for f in gh_paged(f"repos/{repo}/pulls/{pr['number']}/files?per_page=100")]


def rest_login(login: str) -> str:
    """A login as GitHub's REST API writes it: gh writes an app's `app/<slug>`, REST `<slug>[bot]`."""
    return f"{login.removeprefix('app/')}[bot]" if login.startswith("app/") else login


def main_ref(repo_dir: Path) -> str:
    """The checkout's main: origin's, another remote's fetched copy, or the local branch."""
    for ref in ("origin/main", "gh/main", "main"):
        if (
            subprocess.run(
                ["git", "-C", str(repo_dir), "rev-parse", "--verify", "-q", ref], capture_output=True
            ).returncode
            == 0
        ):
            return ref
    raise SystemExit(f"{repo_dir} has no main to look for follow-ups in")


def search_window(since: str, until: str | None) -> str:
    """The window as one `merged:` qualifier: GitHub's older search, which some gh versions still use, takes two of
    them (`merged:>=X merged:<=Y`) as either one and lists every merged pull request."""
    return f"merged:{since}..{until}" if until else f"merged:>={since}"


def merged_in(pr: dict, since: str, until: str | None) -> bool:
    """Whether a pull request was merged in the window, by its merge day in UTC."""
    day = (pr.get("mergedAt") or "")[:10]
    return since <= day <= (until or "9999-12-31")


def unread(pr: dict, files: list[str], under: str | None) -> str:
    """Why a pull request of the window is listed and not read, or '' when it is read."""
    if MEASUREMENT_RE.match(pr["title"]):
        return "the measurement bot's: what it measured reaches the book through the drifted pages"
    if under and not any(path.startswith(under) for path in files):
        return f"no file under {under}"
    return ""


def skip_reason(row: dict, named: set[str] | frozenset[str] = frozenset(), under: str | None = None) -> str:
    """Why the week does not decide a candidate of a pull request it reads, or '' when it does. `named`: the
    commits (their first 7 hex digits) that the author's accepted replies on the threads of that pull request the
    week decides name."""
    kind = row["kind"]
    if kind == "description":
        section = (row.get("section") or "").lower()
        return "" if section.startswith(READ_SECTIONS) else f"its {row.get('section')} section"
    if kind == "review-thread":
        if row.get("state") == "unanswered":
            return "its author did not answer it"
        outside = under and row.get("path") and not row["path"].startswith(under)
        return f"on a file outside {under}" if outside else ""
    if kind == "fix-commit":
        if HOUSEKEEPING_RE.search(row["text"].splitlines()[0] if row["text"] else ""):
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
) -> tuple[list[dict], list[dict], list[dict]]:
    """The candidates of the window's pull requests into `base` that `ledger` does not list; the ledger's lines for
    those, to add once the candidates are written, each with why it was not read (`skip`, '' when it was); and the
    pull requests gh listed that were not merged in the window, left out."""
    prs = gh_json(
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
        "number,title,author,mergedAt,body,files,mergeCommit",
    )
    if len(prs) >= PR_LIMIT:
        raise WindowTooFull(
            f"{len(prs)} pull requests merged into {base} from {since} to {until or 'now'}: gh lists at most "
            f"{PR_LIMIT}, so some may be missing; read a shorter window"
        )
    outside = [pr for pr in prs if not merged_in(pr, since, until)]
    if outside:
        print(
            f"book_weekly.py prs: gh listed {len(outside)} pull requests merged outside {since} to "
            f"{until or 'now'}, left out: "
            + ", ".join(f"#{pr['number']} ({(pr.get('mergedAt') or '?')[:10]})" for pr in outside[:10])
            + (" ..." if len(outside) > 10 else ""),
            file=sys.stderr,
        )
    prs = [pr for pr in prs if merged_in(pr, since, until)]
    done = set()
    if ledger and ledger.is_file():
        done = {json.loads(line)["pr"] for line in ledger.read_text().splitlines() if line.strip()}
    # carried: each fix and revert commit of the pull requests read, by its SHA, and the first that carries it
    rows, read, followed, carried = [], [], {}, {}
    for pr in sorted(prs, key=lambda p: p["number"]):
        number, author = pr["number"], rest_login((pr.get("author") or {}).get("login", ""))
        if number in done:
            continue
        # the measurement bot's are not read: their files, thousands, are not asked for
        files = [] if MEASUREMENT_RE.match(pr["title"]) else pr_files(repo, pr)
        why = unread(pr, files, under)
        read.append({"pr": number, "merged": pr["mergedAt"], "title": pr["title"], "skip": why})
        if why:
            continue
        url = f"https://github.com/{repo}/pull/{number}"
        mine, named = [], set()
        for title, text in body_sections(pr.get("body") or ""):
            if text:
                row = candidate("pr", "description", f"{url} ({title})", text, pr=number, section=title)
                row["skip"] = skip_reason(row)
                mine.append(row)
        for root, replies in threads(gh_paged(f"repos/{repo}/pulls/{number}/comments")):
            state, reply = reply_state(author, replies)
            text = (root.get("body") or "") + (f"\n\nAuthor: {reply}" if reply else "")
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
            if state == "accepted" and not row["skip"]:
                # the fix a thread the week decides names is decided with it
                named.update(sha[:7] for sha in SHA_RE.findall(reply))
            mine.append(row)
        for commit in gh_paged(f"repos/{repo}/pulls/{number}/commits"):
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
        for sha, message in follow_ups(repo_dir, pr["mergedAt"], mine_files, number):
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
            row["merged"] = pr["mergedAt"]
        rows += mine
    # a later commit's `follows` is whole once every pull request is read
    for row in followed.values():
        row["skip"] = skip_reason(row, under=under)
    return rows, read, outside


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

DRIFT_RE = re.compile(r"^DRIFT (cases/\S+\.md) (.+?): (\d+) of its (\d+) speedup")
SUMMARY_RE = re.compile(r"^\d+ case pages listed, ")
DRIFT_COLUMNS = ("id", "page", "stack", "lines", "pairs", "kernels", "changed", "fingerprint", "reviewed")


class ReportCut(Exception):
    """A report of book_case_kernels.py that did not run to its end."""


def _git(top: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(top), *args], capture_output=True, text=True).stdout.strip()


def changed_at(top: Path, path: str) -> int:
    """When the checkout's HEAD last changed a path, in seconds since the epoch; 0 when it never did."""
    return int(_git(top, "log", "-1", "--format=%ct", "HEAD", "--", path) or 0)


def mapped_folders(cases: Path, page: str) -> list[str]:
    """The kernel folders a case page's mapping file names, from the checkout's top (its `sources`' `dir`)."""
    try:
        record = json.loads((cases / f"{Path(page).stem}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return sorted(
        {
            role["dir"]
            for source in (record.get("sources") or {}).values()
            if isinstance(source, dict)
            for role in source.values()
            if isinstance(role, dict) and isinstance(role.get("dir"), str)
        }
    )


def definition_resolver(cases: Path):
    """How a mapping entry names the kernel definition it is taken from: the resolver kept beside the case mappings
    (`book_sources.py`, which finds the definition in the entry's folder by its anchor lines), or, with none there,
    the entry's folder itself."""
    tool = cases.parent / "book_sources.py"
    if not tool.is_file():
        return lambda top, entry: (entry.get("kernel") or {}).get("dir") or ""
    spec = importlib.util.spec_from_file_location("book_sources_beside_the_cases", tool)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.definition_path


def mapped_definitions(cases: Path, page: str, top: Path, resolve) -> tuple[list[str], int]:
    """The kernel definitions a case page's whole kernels are taken from, from the checkout's top, and how many
    entries its mapping file has (an entry that resolves to none counts, and has no definition)."""
    try:
        record = json.loads((cases / f"{Path(page).stem}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [], 0
    entries = [entry for entry in (record.get("sources") or {}).values() if isinstance(entry, dict)]
    return sorted({resolve(top, entry) for entry in entries} - {""}), len(entries)


def fingerprint(lines: list[str]) -> str:
    """What a page's drift is: its DRIFT lines, which name the pairs not stored; it changes when main stores new
    values for the page's kernels or the page changes its pairs."""
    return hashlib.sha1("\n".join(sorted(lines)).encode()).hexdigest()[:12]


REVIEWED = (
    "not-drifted",
    "cannot-check-alone",
)  # what a page whose drift has not changed since is not taken again for


def reviewed_before(folder: Path | None) -> dict[str, tuple[str, str]]:
    """Per drifted page id, an earlier run's fingerprint and its decision, when that decision found nothing to
    refresh (`REVIEWED`): from that run's drift.tsv and decisions.tsv in `folder`."""
    if folder is None:
        return {}
    prints = {row["id"]: row.get("fingerprint", "") for row in read_tsv(folder / "drift.tsv")}
    found = {}
    path = folder / "decisions.tsv"
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
        fields = [field.strip() for field in line.split("\t", 3)]
        if len(fields) == 4 and fields[1] in REVIEWED and prints.get(fields[0]):
            found[fields[0]] = (prints[fields[0]], fields[1])
    return found


def drifted_pages(
    report: str, top: Path, cases: Path, stack: str, reviewed: dict | None = None, resolve=None
) -> list[dict]:
    """book_case_kernels.py's DRIFT lines, one row a page: its Evidence lines (or "the text") and pairs no longer
    stored; whether main stored the values of a kernel definition the page is taken from after `stack` last changed
    (`new`: the commit that wrote the definition, whose file name changes with its values), of none (`old`), or the
    page resolves to no definition (`-`); and a page an earlier run found nothing to refresh on with the same drift
    (`reviewed`, its decision). Taken in this order: not reviewed first, `new`, then the most drifted pairs."""
    if not any(SUMMARY_RE.match(line) for line in report.splitlines()):
        raise ReportCut("the report has no summary line: book_case_kernels.py did not run to its end")
    resolve = resolve or definition_resolver(cases)
    pages: dict[str, list[str]] = defaultdict(list)
    pairs: Counter = Counter()
    for line in report.splitlines():
        match = DRIFT_RE.match(line)
        if match:
            pages[match.group(1)].append(line)
            pairs[match.group(1)] += int(match.group(3))
    stacked = changed_at(top, stack)
    rows = []
    for page, lines in pages.items():
        definitions, entries = mapped_definitions(cases, page, top, resolve)
        times = [changed_at(top, definition) for definition in definitions]
        after = sum(when > stacked for when in times)
        ident, mark = f"drift:{Path(page).stem}", fingerprint(lines)
        before = (reviewed or {}).get(ident)
        rows.append(
            {
                "id": ident,
                "page": page,
                "stack": "-" if not definitions or not stacked else ("new" if after else "old"),
                "lines": len(lines),
                "pairs": pairs[page],
                "kernels": f"{after}/{entries}",
                "changed": time.strftime("%Y-%m-%d", time.gmtime(max(times))) if any(times) else "-",
                "fingerprint": mark,
                "reviewed": before[1] if before and before[0] == mark else "-",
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

TODO_COLUMNS = ("id", "pr", "kind", "state", "summary")
KIND_ORDER = ("description", "review-thread", "fix-commit", "follow-up", "revert")
TEXT_CHARS = 2400  # of a candidate's text in the digest; prs.jsonl holds all of it


def one_line(text: str, chars: int) -> str:
    folded = re.sub(r"\s+", " ", text).strip()
    return folded if len(folded) <= chars else folded[: chars - 1] + "…"


def digest(
    folder: Path, since: str | None = None, until: str | None = None
) -> tuple[str, list[dict], list[str]]:
    """The week's candidates to decide, by pull request (forge records by campaign) with their texts, then the
    drifted case pages and what was not read; the same candidates one a line; and the candidates of a pull request
    merged outside the window, which the week cannot be read with."""
    rows = []
    for name in ("prs.jsonl", "forge.jsonl"):
        rows += _json_lines(folder / name)
    unique = list({row["id"]: row for row in rows}.values())
    todo = [row for row in unique if not row.get("skip")]
    outside = [
        f"{row['id']} ({row['where']}) was merged {row.get('merged') or 'on no day'}, outside {since} to {until}"
        for row in todo
        if row["source"] == "pr" and since and not merged_in({"mergedAt": row.get("merged")}, since, until)
    ]
    try:
        window = json.loads((folder / "window.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        window = {}
    titles = {entry["pr"]: entry.get("title", "") for entry in window.get("prs", [])}
    drift = read_tsv(folder / "drift.tsv")

    groups: dict[str, list[dict]] = defaultdict(list)
    for row in todo:
        groups[f"#{row['pr']}" if row["source"] == "pr" else f"forge {row.get('campaign', '?')}"].append(row)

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
            f"{len(read)} read, {len(listed) - len(read)} listed only (Not read, below); "
            f"{len(window.get('outside', []))} that gh listed from outside the window left out.",
            "",
        ]
    to_decide = Counter(row["kind"] for row in todo)
    dropped = Counter(row["kind"] for row in unique if row.get("skip"))
    lines += ["| kind | to decide | not decided |", "|---|---|---|"]
    for kind in sorted(set(to_decide) | set(dropped), key=lambda kind: -to_decide[kind]):
        lines.append(f"| {kind} | {to_decide[kind]} | {dropped[kind]} |")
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
            text = item["text"] if len(item["text"]) <= TEXT_CHARS else item["text"][:TEXT_CHARS] + " …"
            lines += [
                "",
                f"### `{item['id']}` {item['kind']}{section}{state}{where}",
                "",
                item["where"],
                "",
                *(f"> {line}" for line in text.splitlines()),
            ]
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
    order = sorted(
        todo,
        key=lambda row: (
            group_order(f"#{row['pr']}" if row["source"] == "pr" else f"forge {row.get('campaign', '?')}"),
            kind_order(row),
        ),
    )
    table = [
        {
            "id": row["id"],
            "pr": row["pr"] if row["source"] == "pr" else row.get("campaign", "-"),
            "kind": row["kind"],
            "state": row.get("state") or "-",
            "summary": one_line(row["text"], 160),
        }
        for row in order
    ]
    return "\n".join(lines) + "\n", table, outside


# ------------------------------------------------------------------------------------------------------ decisions

CANDIDATE_DECISIONS = (
    "changed",  # the book now says what it teaches
    "corrected",  # a line of the corrections table
    "qualified",  # a line of the corrections table
    "already-in-book",  # a page says it already
    "not-kernel-knowledge",  # process, tests or CI, not how a kernel is written or measured
    "repo-rule",  # one of this repository's own rules: for the pull request's body
    "serving-defect",  # the defect of a kernel serving today: left out
    "needs-claim-no-test",  # a claim a GPU must confirm that no test can be written for: for the body
    "deferred",  # none of these yet, with what is missing to decide it
)
DRIFT_DECISIONS = ("refreshed", "not-drifted", "cannot-check-alone", "corrected", "old-stack", "deferred")
ON_A_PAGE = ("changed", "corrected", "qualified", "already-in-book")
CHANGES = ("changed", "corrected", "qualified", "refreshed")  # a decision that changes the book
DEFERRED_SHARE = 0.2  # of the candidates, at most
DRIFT_PAGES = 5  # drifted pages refreshed a run, at least (until none is left to take)
MOVE_RE = re.compile(r"\d+(?:\.\d+)?\s*%")  # a not-drifted page's reason gives the largest move it found
REASON_WORDS = 4  # a deferral's reason has at least this many words
SAME_REASON_AT_MOST = 3  # deferrals that may share one reason
NO_REASON_RE = re.compile(
    r"^\W*(?:not (?:yet )?(?:read|looked at|reviewed)|no time|out of time|later|left for later|"
    r"next (?:week|window|run)|deferred|todo|tbd)\b",
    re.IGNORECASE,
)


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


def check_decisions(
    folder: Path, opened: bool = True, manifest: Path | None = None, cases: Path | None = None
) -> tuple[list[str], list[str]]:
    """What decisions.tsv decided, as counts, and what is wrong with it against todo.tsv and drift.tsv; with
    `opened` false (no pull request was opened), a decision that changes the book is wrong too. With `manifest`, a
    refreshed page names the kernel folders it refreshed (its page column, comma-separated), each a folder the page
    maps (`cases`, the mapping files, when given) and measured by a validate claim on that page."""
    candidates = {row["id"]: row for row in read_tsv(folder / "todo.tsv")}
    pages = {row["id"]: row for row in read_tsv(folder / "drift.tsv")}
    claims = refresh_claims(manifest) if manifest is not None else {}
    path = folder / "decisions.tsv"
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    wrong, decided, reasons = [], {}, defaultdict(list)
    for n, line in enumerate(lines, 1):
        if not line.strip() or line.startswith("#") or line.startswith("id\t"):
            continue
        fields = [field.strip() for field in line.split("\t", 3)]
        if len(fields) < 4:
            wrong.append(
                f"line {n}: not four tab-separated fields (id, decision, page, reason): {line[:100]}"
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
        decided[ident] = decision
        if decision not in allowed:
            wrong.append(f"line {n}: {ident}: {decision!r} is not one of {', '.join(allowed)}")
        elif decision in ON_A_PAGE and ident in candidates and page in ("", "-"):
            wrong.append(f"line {n}: {ident} is {decision}: name the page")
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
        elif decision == "deferred":
            if len(re.findall(r"\w+", reason)) < REASON_WORDS or NO_REASON_RE.search(reason):
                wrong.append(f"line {n}: {ident} is deferred with no reason of its own: {reason!r}")
            reasons[re.sub(r"\W+", " ", reason).strip().lower()].append(ident)
    missing = [ident for ident in candidates if ident not in decided]
    if missing:
        wrong.append(
            f"{len(missing)} of the {len(candidates)} candidates have no decision: {', '.join(missing[:8])}"
            + (" …" if len(missing) > 8 else "")
        )
    deferred = sum(decided.get(ident) == "deferred" for ident in candidates)
    if deferred > DEFERRED_SHARE * len(candidates):
        wrong.append(
            f"{deferred} of the {len(candidates)} candidates are deferred: at most {DEFERRED_SHARE:.0%}"
        )
    for reason, idents in reasons.items():
        if len(idents) > SAME_REASON_AT_MOST:
            wrong.append(f"{len(idents)} deferrals share one reason ({reason!r}): each says what keeps it")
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
    if skipped:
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
        help="an earlier run's drift.tsv and decisions.tsv: a page it found nothing to refresh on, with the same drift, "
        "is taken last",
    )
    drift.add_argument("--out", type=Path, required=True)
    dig = sub.add_parser("digest", help="the candidates to decide, by pull request, and todo.tsv")
    dig.add_argument("folder", type=Path)
    dig.add_argument("--since", help="the window's first day: a candidate merged before it is refused")
    dig.add_argument("--until", help="the window's last day")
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
    args = parser.parse_args(argv)
    if args.cmd == "prs":
        if not args.repo:
            args.repo = gh_json("repo", "view", "--json", "nameWithOwner", cwd=args.repo_dir)["nameWithOwner"]
        try:
            rows, read, outside = collect_prs(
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
        window = {
            "since": args.since,
            "until": args.until,
            "outside": [{"pr": pr["number"], "merged": pr.get("mergedAt")} for pr in outside],
            "prs": read,
        }
        (args.out / "window.json").write_text(json.dumps(window, indent=1) + "\n", encoding="utf-8")
        print(
            f"{len(read)} pull requests merged {args.since} to {args.until or 'now'}: "
            f"{sum(not entry['skip'] for entry in read)} read, {sum(bool(entry['skip']) for entry in read)} "
            f"listed only; {len(outside)} listed from outside the window, left out"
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
    elif args.cmd == "digest":
        text, table, outside = digest(args.folder, args.since, args.until)
        (args.folder / "digest.md").write_text(text, encoding="utf-8")
        write_tsv(args.folder / "todo.tsv", TODO_COLUMNS, table)
        print(text.split("\n\n## ", 1)[0])
        for line in outside:
            print(f"book_weekly.py digest: {line}", file=sys.stderr)
        return 1 if outside else 0
    else:
        report, wrong = check_decisions(args.folder, not args.no_pull_request, args.manifest, args.cases)
        print("\n".join(report))
        for line in wrong:
            print(f"DECISIONS: {line}")
        return 1 if wrong else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
