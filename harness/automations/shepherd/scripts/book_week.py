"""What a run of weekly-book-update is for: the window of merged pull requests its agent reads, or nothing to do.

A window is whole days in UTC, as GitHub's `merged:` search counts them, and ends on the last day that is over
when the run starts: a pull request merged later on the run's own day is in the next window. A book pull request
carries its window in its branch, `book-weekly/<since>_<until>`. The next window starts the day after the newest
merged one ends. Until one is merged it starts where the earliest unmerged one did (or seven days back, when there
is none), so a window whose pull request was closed unmerged is read again whole, a window given by hand too.
A window is at most `MAX_WINDOW_DAYS` long, a week: one that would be longer, after weeks of closed pull requests,
ends that many days after it starts, and the next run goes on from there.
While a book pull request is open the timer does nothing: its GPU check and its review come first.

A run that book-gpu-verify started is an update of the open book pull request: it reads the results of that GPU
check (`--results`, the artifact book-verify-results) and its round. The round after the last one GPU check may run
(`MAX_ROUNDS`) is final: its agent writes no new claim.

    python3 book_week.py phase [--today YYYY-MM-DD] [--since YYYY-MM-DD]
    python3 book_week.py phase --results <results.json>

prints one JSON object: `phase` (`open`, `update` or `off`), `since`, `until`, `branch`, `pr` (the open book pull
request, or null), `round` (the round of claims this run writes), `final`, `check_run` (an update's GPU check run)
and `reason`.
"""

import argparse
import json
import re
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone

LABEL, BRANCH_PREFIX = "book-weekly", "book-weekly/"
DAY = r"\d{4}-\d{2}-\d{2}"
BRANCH_PATTERN = re.compile(rf"{re.escape(BRANCH_PREFIX)}({DAY})_({DAY})")
FIRST_WINDOW_DAYS = 7
# One week, as much as one run decides: 2026-12-07 to 12-13 merged 88 pull requests into main, 56 of them read (a
# kernel plugin changed), 288 candidates to decide in them and 56 case pages drifted; three weeks at that pace are
# about 860 candidates, more than a run of 600 turns decides one by one. A longer window is read a week at a time.
MAX_WINDOW_DAYS = 7
# GitHub starts no workflow when the update's run ends: a timed or dispatched run, its GPU check and the update are as
# far as workflow_run chains them (seen 12-14), so a second GPU check would never run and its pull request would stay
# a draft. The update after the first check is final.
MAX_ROUNDS = 1


def run_gh(*command):
    return subprocess.run(["gh", *command], capture_output=True, text=True, check=True).stdout


def utc_today(now=None):
    return (now or datetime.now(timezone.utc)).astimezone(timezone.utc).date()


def book_pulls():
    fields = "number,state,headRefName,mergedAt"
    pulls = json.loads(
        run_gh("pr", "list", "--label", LABEL, "--state", "all", "--limit", "200", "--json", fields)
    )
    return [pull for pull in pulls if BRANCH_PATTERN.fullmatch(pull["headRefName"])]


def window(pull):
    since, until = BRANCH_PATTERN.fullmatch(pull["headRefName"]).groups()
    return date.fromisoformat(since), date.fromisoformat(until)


def phase(today=None, since=None):
    until = (today or utc_today()) - timedelta(days=1)
    pulls = book_pulls()
    opened = sorted((pull for pull in pulls if pull["state"] == "OPEN"), key=lambda pull: pull["number"])
    off = {
        "phase": "off",
        "since": None,
        "until": None,
        "branch": None,
        "pr": None,
        "round": None,
        "final": False,
    }
    if opened:
        pr = opened[-1]
        return {
            **off,
            "pr": pr["number"],
            "reason": f"#{pr['number']} ({pr['headRefName']}) is open: its review first",
        }
    merged = [window(pull)[1] for pull in pulls if pull["state"] == "MERGED"]
    if since is not None:
        source = "given"
    elif merged:
        since, source = (
            max(merged) + timedelta(days=1),
            f"the day after {max(merged)}, the newest merged window's end",
        )
    else:
        starts = [window(pull)[0] for pull in pulls]
        if starts:
            since, source = min(starts), f"{min(starts)}, where the earliest unmerged window started"
        else:
            since, source = until - timedelta(days=FIRST_WINDOW_DAYS - 1), "seven days back"
    if since > until:
        return {
            **off,
            "reason": f"the window would start {since} ({source}), after {until}, the last day over",
        }
    if (until - since).days >= MAX_WINDOW_DAYS:
        until = since + timedelta(days=MAX_WINDOW_DAYS - 1)
        source += f"; it ends {MAX_WINDOW_DAYS} days on, and the next run goes on from there"
    return {
        **off,
        "phase": "open",
        "since": since.isoformat(),
        "until": until.isoformat(),
        "branch": f"{BRANCH_PREFIX}{since.isoformat()}_{until.isoformat()}",
        "round": 1,
        "reason": f"pull requests merged {since} to {until} (UTC); the window starts {source}",
    }


def update_phase(results):
    """The update of the open book pull request that the GPU check whose results these are was run for."""
    off = {
        "phase": "off",
        "since": None,
        "until": None,
        "branch": None,
        "pr": None,
        "round": None,
        "final": False,
    }
    opened = [pull for pull in book_pulls() if pull["state"] == "OPEN"]
    pr, checked = results.get("pr"), results.get("round")
    match = [pull for pull in opened if pull["number"] == pr]
    if not match or not isinstance(checked, int):
        return {**off, "reason": f"the GPU check names #{pr}, which is no open book pull request"}
    since, until = window(match[0])
    statuses = [entry.get("status") for entry in results.get("claims", {}).values()]
    return {
        **off,
        "phase": "update",
        "since": since.isoformat(),
        "until": until.isoformat(),
        "branch": match[0]["headRefName"],
        "pr": pr,
        "round": checked + 1,
        "final": checked >= MAX_ROUNDS,
        "check_run": results.get("run_url"),
        "reason": f"round {checked} of #{pr} checked: "
        + (
            ", ".join(f"{statuses.count(s)} {s}" for s in ("PASS", "FAIL", "NOT_RUN") if s in statuses)
            or "no claim"
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="What a run of weekly-book-update is for.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    phase_parser = subparsers.add_parser("phase", help="the window to read, or nothing to do")
    phase_parser.add_argument(
        "--today",
        type=date.fromisoformat,
        help="take this day for today (UTC); the window ends the day before",
    )
    phase_parser.add_argument("--since", type=date.fromisoformat, help="start the window on this day")
    phase_parser.add_argument(
        "--results", help="the GPU check's results.json: an update of the open pull request"
    )
    args = parser.parse_args(argv)
    try:
        if args.results:
            result = update_phase(json.loads(open(args.results).read()))
        else:
            result = phase(args.today, args.since)
    except subprocess.CalledProcessError as error:
        print(f"book_week.py {args.command}: {(error.stderr or str(error)).strip()}", file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
