"""What a run of weekly-book-update is for: the window of merged pull requests its agent reads, or nothing to do.

A window is whole days in UTC, as GitHub's `merged:` search counts them, and ends on the last day that is over
when the run starts: a pull request merged later on the run's own day is in the next window. A book pull request
carries its window in its branch, `book-weekly/<since>_<until>`. The next window starts the day after the newest
merged one ends. Until one is merged it starts where the earliest unmerged one did (or seven days back, when there
is none), so a window whose pull request was closed unmerged is read again whole, a window given by hand too.
While a book pull request is open the run does nothing: its review comes first.

    python3 book_week.py phase [--today YYYY-MM-DD] [--since YYYY-MM-DD]

prints one JSON object: `phase` (`open` or `off`), `since`, `until`, `branch`, `pr` (the open book pull request,
or null) and `reason`.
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
    off = {"phase": "off", "since": None, "until": None, "branch": None, "pr": None}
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
    return {
        **off,
        "phase": "open",
        "since": since.isoformat(),
        "until": until.isoformat(),
        "branch": f"{BRANCH_PREFIX}{since.isoformat()}_{until.isoformat()}",
        "reason": f"pull requests merged {since} to {until} (UTC); the window starts {source}",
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
    args = parser.parse_args(argv)
    try:
        result = phase(args.today, args.since)
    except subprocess.CalledProcessError as error:
        print(f"book_week.py {args.command}: {(error.stderr or str(error)).strip()}", file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
