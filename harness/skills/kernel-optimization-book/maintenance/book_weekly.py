#!/usr/bin/env python3
"""Gather what a week taught, for the week's change to this book: the candidates a person or an agent then reads.

Two sources, each written as JSON lines of candidates (`source`, `kind`, `where`, `text`, `signals`, `state`):

- `prs`: the pull requests merged into the repository's main in a window, read through `gh` (GET only); a window of
  `PR_LIMIT` or more is refused rather than read in part. From each: the
  sections of its description that say what it gave up or did not run (Tradeoffs, Not run, Risk, Tried and left
  out, Known limits, Review fixes); its inline review threads with the author's reply, classed as accepted
  ("Fixed in", "Confirmed", ...), declined ("Kept", "Pre-existing", ...) or unanswered; its own fix and revert
  commits (squashed away on main, kept on the pull request); and the later commits on main that fix or revert
  files it changed, found by the files, since a follow-up rarely names the pull request it fixes, once however many
  of the window's pull requests it follows (`follows`). The measurement bot's pull requests are read by title,
  with the files they changed and their commit on main (`files`, `commit`). A pull request's files are gh's first
  100 and, past those, its commit's on main.
- `forge`: forge-loop campaigns' records. Each round's NEGATIVES, HELD-FIXED and DISPROOF lines; the planning
  agent's `KB: no-match` questions; directions kept with a gain, and directions whose expected gain was far from
  what was measured; operator messages (forge-say); the validator's findings and demotions
  (`$RUN/*_validate/*/report.json`); lanes dropped from a fan-out round; why a campaign stopped (`run_terminated`,
  `STOP_REASON` of node_forge.sh); and each failing tool command, with the book page that already names its error,
  when one does (a page that exists and still did not help). A campaign is named by its folder, its task folder
  `$RUN`, its workspace or its forge_experiments/.

    python maintenance/book_weekly.py prs --since 2026-12-03 --out week/          # writes week/prs.jsonl
    python maintenance/book_weekly.py forge <campaign> ... --out week/            # writes week/forge.jsonl
    python maintenance/book_weekly.py digest week/                                # week/digest.md, by kind

`--ledger FILE` (with `prs`) skips the pull requests the file lists and, once their candidates are written, adds the
ones read; with it the candidates already in the output stay. Needs `gh` logged in for `prs`, and a checkout of the
repository with its main for the follow-ups (`--repo-dir`, default the one this book is kept in). Writes nothing in
the book.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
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
# The measurement bot's pull requests (stored speedups and times): read by title alone. Every other pull request,
# another bot's or app's included (shepherd's deliveries), is read whole.
MEASUREMENT_RE = re.compile(r"^perf: measurements\b")
PR_LIMIT = 1000  # gh's --limit: a window this full may have lost some, and a later window starts after it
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


def pr_files(repo_dir: Path, pr: dict) -> list[str]:
    """The files a merged pull request changed: gh's list, or past its first GH_FILES all of them, from the
    pull request's commit on main when the clone has it."""
    files = [f["path"] for f in pr.get("files") or []]
    oid = (pr.get("mergeCommit") or {}).get("oid", "")
    if len(files) < GH_FILES or not oid:
        return files
    out = subprocess.run(
        ["git", "-C", str(repo_dir), "diff-tree", "-r", "--root", "--no-commit-id", "--name-only", oid],
        capture_output=True,
        text=True,
    )
    return out.stdout.splitlines() if out.returncode == 0 and out.stdout.strip() else files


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


def collect_prs(
    since: str, until: str | None, repo: str, repo_dir: Path, ledger: Path | None, base: str = "main"
) -> tuple[list[dict], list[dict]]:
    """The candidates of the window's pull requests into `base` that `ledger` does not list, and the ledger's lines
    for those read, to add once the candidates are written."""
    window = f"merged:>={since}" + (f" merged:<={until}" if until else "")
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
        window,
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
    done = set()
    if ledger and ledger.is_file():
        done = {json.loads(line)["pr"] for line in ledger.read_text().splitlines() if line.strip()}
    rows, read, followed = [], [], {}
    for pr in sorted(prs, key=lambda p: p["number"]):
        number, author = pr["number"], (pr.get("author") or {}).get("login", "")
        if number in done:
            continue
        read.append({"pr": number, "merged": pr["mergedAt"]})
        url = f"https://github.com/{repo}/pull/{number}"
        files = pr_files(repo_dir, pr)
        if MEASUREMENT_RE.match(pr["title"]):
            # the title says nothing of what was measured: the files and the commit on main do
            commit = (pr.get("mergeCommit") or {}).get("oid", "")[:10]
            rows.append(
                candidate("pr", "measurement", url, pr["title"], files=files, commit=commit, pr=number)
            )
            continue
        for title, text in body_sections(pr.get("body") or ""):
            if text:
                rows.append(candidate("pr", "description", f"{url} ({title})", text, pr=number))
        for root, replies in threads(gh_paged(f"repos/{repo}/pulls/{number}/comments")):
            state, reply = reply_state(author, replies)
            text = (root.get("body") or "") + (f"\n\nAuthor: {reply}" if reply else "")
            rows.append(
                candidate(
                    "pr",
                    "review-thread",
                    root.get("html_url") or url,
                    text,
                    state,
                    reviewer=(root.get("user") or {}).get("login"),
                    path=root.get("path"),
                    pr=number,
                )
            )
        for commit in gh_paged(f"repos/{repo}/pulls/{number}/commits"):
            message = (commit.get("commit") or {}).get("message") or ""
            subject = message.splitlines()[0] if message else ""
            if FIX_SUBJECT_RE.search(subject) or len(signals(message)) >= 2:
                rows.append(
                    candidate("pr", "fix-commit", f"{url}/commits/{commit['sha'][:10]}", message, pr=number)
                )
        for sha, message in follow_ups(repo_dir, pr["mergedAt"], files, number):
            if sha in followed:
                # a commit that changes the files of several of the window's pull requests is one candidate
                followed[sha]["follows"].append(number)
                continue
            kind = "revert" if message.lower().startswith("revert") else "follow-up"
            followed[sha] = candidate(
                "pr", kind, f"https://github.com/{repo}/commit/{sha}", message, pr=number, follows=[number]
            )
            rows.append(followed[sha])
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


# --------------------------------------------------------------------------------------------------------- digest


def digest(folder: Path) -> str:
    rows = []
    for name in ("prs.jsonl", "forge.jsonl"):
        rows += _json_lines(folder / name)
    unique = {row["id"]: row for row in rows}.values()
    by_kind = defaultdict(list)
    for row in unique:
        by_kind[row["kind"]].append(row)
    lines = [f"# The week's candidates: {len(unique)}", ""]
    lines.append("| kind | candidates | with signals |")
    lines.append("|---|---|---|")
    for kind, items in sorted(by_kind.items(), key=lambda kv: -len(kv[1])):
        lines.append(f"| {kind} | {len(items)} | {sum(bool(i['signals']) for i in items)} |")
    for kind, items in sorted(by_kind.items()):
        lines += ["", f"## {kind}", ""]
        for item in sorted(items, key=lambda i: (-len(i["signals"]), i["where"])):
            text = re.sub(r"\s+", " ", item["text"])[:300]
            state = f" [{item['state']}]" if item.get("state") else ""
            lines.append(f"- {item['where']}{state} ({', '.join(item['signals']) or '-'}): {text}")
    return "\n".join(lines) + "\n"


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
    prs.add_argument("--ledger", type=Path, help="skip the pull requests listed here, and add those read")
    prs.add_argument("--out", type=Path, required=True)
    forge = sub.add_parser("forge", help="forge-loop campaigns' records")
    forge.add_argument("campaigns", nargs="+", type=Path)
    forge.add_argument("--out", type=Path, required=True)
    dig = sub.add_parser("digest", help="the candidates of a folder, by kind, as Markdown")
    dig.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.cmd == "prs":
        if not args.repo:
            args.repo = gh_json("repo", "view", "--json", "nameWithOwner", cwd=args.repo_dir)["nameWithOwner"]
        try:
            rows, read = collect_prs(args.since, args.until, args.repo, args.repo_dir, args.ledger, args.base)
        except WindowTooFull as error:
            print(f"book_weekly.py prs: {error}", file=sys.stderr)
            return 1
        out = args.out / "prs.jsonl"
        if args.ledger:
            # the pull requests the ledger skips keep the candidates an earlier run wrote here
            kept = {row["id"]: row for row in _json_lines(out)}
            rows = list({**kept, **{row["id"]: row for row in rows}}.values())
        write_rows(out, rows)
        if args.ledger and read:
            with args.ledger.open("a", encoding="utf-8") as handle:
                handle.writelines(json.dumps(entry) + "\n" for entry in read)
    elif args.cmd == "forge":
        write_rows(args.out / "forge.jsonl", collect_forge(args.campaigns))
    else:
        text = digest(args.folder)
        (args.folder / "digest.md").write_text(text, encoding="utf-8")
        print(text.split("\n\n## ", 1)[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
