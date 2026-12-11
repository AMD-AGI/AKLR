"""What a run of weekly-book-update is for: the window of merged pull requests its agent reads, or nothing to do.

A book pull request carries its window's last day in its branch, `book-weekly/<until>`. The window starts the day
after the newest merged one's last day, so a week whose pull request was closed unmerged is read again, and runs
seven days back when none was merged. While a book pull request is open the run does nothing: its review comes
first, and the next window starts where it ends once it is merged.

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

BEIJING_TZ = timezone(timedelta(hours=8))
LABEL, BRANCH_PREFIX = "book-weekly", "book-weekly/"
BRANCH_PATTERN = re.compile(rf"{re.escape(BRANCH_PREFIX)}(\d{{4}}-\d{{2}}-\d{{2}})")
FIRST_WINDOW_DAYS = 7


def run_gh(*command):
    return subprocess.run(["gh", *command], capture_output=True, text=True, check=True).stdout


def beijing_today(now=None):
    return (now or datetime.now(BEIJING_TZ)).astimezone(BEIJING_TZ).date()


def book_pulls():
    fields = "number,state,headRefName,mergedAt"
    pulls = json.loads(
        run_gh("pr", "list", "--label", LABEL, "--state", "all", "--limit", "200", "--json", fields)
    )
    return [pull for pull in pulls if BRANCH_PATTERN.fullmatch(pull["headRefName"])]


def window_end(pull):
    return date.fromisoformat(BRANCH_PATTERN.fullmatch(pull["headRefName"])[1])


def phase(today=None, since=None):
    until = today or beijing_today()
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
    merged = [pull for pull in pulls if pull["state"] == "MERGED"]
    if since is None:
        ends = [window_end(pull) for pull in merged]
        since = max(ends) + timedelta(days=1) if ends else until - timedelta(days=FIRST_WINDOW_DAYS)
        source = (
            f"the day after {max(ends)}, the newest merged window's last day" if ends else "seven days back"
        )
    else:
        source = "given"
    if since > until:
        return {**off, "reason": f"the window would start {since} ({source}), after today {until}"}
    return {
        **off,
        "phase": "open",
        "since": since.isoformat(),
        "until": until.isoformat(),
        "branch": f"{BRANCH_PREFIX}{until.isoformat()}",
        "reason": f"pull requests merged {since} to {until}; the window starts {source}",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="What a run of weekly-book-update is for.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    phase_parser = subparsers.add_parser("phase", help="the window to read, or nothing to do")
    phase_parser.add_argument(
        "--today", type=date.fromisoformat, help="take this day for today (Beijing time)"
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
