"""What a run of weekly-book-update is for: the window of merged pull requests its agent reads, or nothing to do.

A window is whole days in UTC, as GitHub's `merged:` search counts them, and ends on the last day that is over
when the run starts: a pull request merged later on the run's own day is in the next window. A book pull request
carries its window in its branch, `book-weekly/<since>_<until>`. A window is finished when its book pull request is
merged, or when an opening run on main decided every candidate of it, changed nothing and ended in success: that
run opens no pull request (its agent ends with `noop`) and leaves the window in an artifact, `FINISHED`, which
GitHub keeps 90 days. The next window starts the day after the newest finished one ends. Until one is finished it
starts where the earliest unmerged one did (or seven days back, when there is none), so a window whose pull request
was closed unmerged is read again whole, a window given by hand too.
A window is at most `MAX_WINDOW_DAYS` long, a week: one that would be longer ends that many days after it starts.
The timer runs daily and does nothing while the window is shorter; a window given by hand is read however short.
While a book pull request is open the timer opens no other: its GPU check and its review come first. One still a draft
when the week after its window is over, and its GPU checks have had their days, is stuck and waits for a person: the
next window starts the day after its own and takes up the claims it left unmeasured (book_weekly.py `carry`). Closed
unmerged later, its own window is read again before the next one.

A run that book-gpu-verify started is an update of the open book pull request: it reads the results of that GPU
check (`--results`, the artifact book-verify-results) and its round. The round after the last one GPU check may run
(`MAX_ROUNDS`) is final: its agent writes no new claim.

A GPU check rejected at startup can use the same bounded retries if its original draft can be verified.
A GPU check that measured nothing because no GPU could be used (its `outcome` is `infrastructure`) says nothing of
the claims: no agent runs, the pull request stays a draft, and the timer hands the same claims on again (`recheck`),
`MAX_ATTEMPTS` times in all. The last one's update takes back what was not measured. A pull request is made ready
(`ready`) only when a GPU measured one of its claims, or it had none to measure.

    python3 book_week.py phase [--today YYYY-MM-DD] [--since YYYY-MM-DD]
    python3 book_week.py phase --results <results.json>

prints one JSON object: `phase` (`open`, `update`, `recheck` or `off`), `since`, `until`, `branch`, `pr` (the open
book pull request, or null), `round` (the round of claims this run writes), `final`, `ready` (whether an update may
make the pull request ready), `attempt` (which GPU check of the round comes next), `claims_run` (a recheck's: the run
whose claims it hands on), `check_run` (an update's GPU check run) and `reason`.
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

LABEL, BRANCH_PREFIX = "book-weekly", "book-weekly/"
DAY = r"\d{4}-\d{2}-\d{2}"
BRANCH_PATTERN = re.compile(rf"{re.escape(BRANCH_PREFIX)}({DAY})_({DAY})")
FIRST_WINDOW_DAYS = 7
# a week at December 2026's pace, about 290 candidates, is as much as one run decides one by one
MAX_WINDOW_DAYS = 7
# GitHub starts no workflow when the update's run ends: a timed or dispatched run, its GPU check and the update are as
# far as workflow_run chains them (seen 12-14), so a second GPU check would never run and its pull request would stay
# a draft. The update after the first check is final.
MAX_ROUNDS = 1
# GPU checks of the same claims, while none finds a GPU it can use: one a day, so the last is over before the next
# window is due
MAX_ATTEMPTS = 3
RESULTS = "book-verify-results"  # the artifact a GPU check leaves
RESULTS_READ = 5  # of the newest GPU checks, those looked through for a pull request's
# The artifact an opening run that decided every candidate and changed nothing leaves: `window.json`, its window. The
# workflow's post-step writes it from the gate's output, after the decisions' check passed it.
FINISHED = "book-weekly-window"


OFF = {
    "phase": "off",
    "since": None,
    "until": None,
    "branch": None,
    "pr": None,
    "round": None,
    "final": False,
    "ready": False,
    "attempt": None,
}


def run_gh(*command):
    return subprocess.run(["gh", *command], capture_output=True, text=True, check=True).stdout


def utc_today(now=None):
    return (now or datetime.now(timezone.utc)).astimezone(timezone.utc).date()


def book_pulls():
    fields = "number,state,headRefName,createdAt,mergedAt,isDraft"
    pulls = json.loads(
        run_gh("pr", "list", "--label", LABEL, "--state", "all", "--limit", "200", "--json", fields)
    )
    return [pull for pull in pulls if BRANCH_PATTERN.fullmatch(pull["headRefName"])]


def window(pull):
    since, until = BRANCH_PATTERN.fullmatch(pull["headRefName"]).groups()
    return date.fromisoformat(since), date.fromisoformat(until)


def kept_runs(artifact):
    """The runs on main that left an artifact of this name GitHub still keeps, the newest first."""
    listed = run_gh(
        "api",
        "--paginate",
        f"repos/{{owner}}/{{repo}}/actions/artifacts?name={artifact}&per_page=100",
        "--jq",
        ".artifacts[]",
    )
    runs = set()
    for line in listed.splitlines():
        entry = json.loads(line)
        run = entry.get("workflow_run") or {}
        if not entry.get("expired") and run.get("head_branch") == "main":
            runs.add(run["id"])
    return sorted(runs, reverse=True)


def read_artifact(run, artifact, name):
    """A JSON file of a run's artifact."""
    with tempfile.TemporaryDirectory() as folder:
        run_gh("run", "download", str(run), "-n", artifact, "-D", folder)
        return json.loads((Path(folder) / name).read_text())


def last_check(pr):
    """The results of the newest GPU check of a pull request, or None."""
    for run in kept_runs(RESULTS)[:RESULTS_READ]:
        results = read_artifact(run, RESULTS, "results.json")
        if results.get("pr") == pr:
            return results
    return None


def is_count(value):
    return type(value) is int and value > 0


def attempts_left(results):
    """Whether the claims of a GPU check go to one again: no GPU could be used, it was not the last attempt, and it
    says which run's claims they are. What it says was written beside the claims' own tests, so a value that is no
    number is one there is no going on from: its update is the last."""
    return (
        results.get("outcome") == "infrastructure"
        and is_count(results.get("attempt", 1))
        and results.get("attempt", 1) < MAX_ATTEMPTS
        and is_count(results.get("claims_run"))
        and is_count(results.get("round"))
    )


def finished_windows():
    """Each window an opening run on main finished with nothing to change, its days and the run: from the
    artifacts `FINISHED` GitHub still keeps, of the runs that ended in success (a run whose safe outputs failed
    after its check, and one on another ref, finish nothing)."""
    ends = []
    for run in kept_runs(FINISHED):
        if (
            run_gh("run", "view", str(run), "--json", "conclusion", "--jq", ".conclusion").strip()
            != "success"
        ):
            continue
        finished = read_artifact(run, FINISHED, "window.json")
        ends.append((date.fromisoformat(finished["since"]), date.fromisoformat(finished["until"]), run))
    return ends


def passed_over(pulls, finished):
    """The pull requests closed unmerged whose window a later one was opened past, as past a stuck draft's, and that
    none has finished since: the later one's end would hide them for good. The earliest window first."""
    done = [window(pull) for pull in pulls if pull["state"] == "MERGED"]
    done += [(start, end) for start, end, _ in finished]
    starts = [window(pull)[0] for pull in pulls] + [start for start, _ in done]
    lost = []
    for pull in pulls:
        start, end = window(pull)
        if (
            pull["state"] == "CLOSED"
            and any(other > end for other in starts)
            and not any(first <= start and end <= last for first, last in done)
        ):
            lost.append(pull)
    return sorted(lost, key=window)


def stuck(pull, until):
    """Whether an open book pull request holds the next window up no more: a draft, when that window is over (`until`
    is the last day over) and the days of its own GPU checks are too."""
    opened = datetime.fromisoformat(pull["createdAt"].replace("Z", "+00:00")).date()
    return (
        pull["isDraft"]
        and until - window(pull)[1] >= timedelta(days=MAX_WINDOW_DAYS)
        and until - opened >= timedelta(days=MAX_ATTEMPTS)
    )


def rejected_check(pull):
    """A startup failure leaves no results, even from the fallback job. Recover only a proven hand-off.

    Use the latest claims on main and the originating run's PR creation receipt. A branch name alone
    can identify an earlier draft closed unmerged and reopened as a different pull request.
    """
    runs = kept_runs("book-verify")
    if not runs:
        return None
    newest = runs[0]
    phase = read_artifact(newest, "book-verify", "phase.json")
    source = phase.get("claims_run")
    if not (
        phase.get("phase") == "open"
        and phase.get("branch") == pull["headRefName"]
        and phase.get("pr") in (None, pull["number"])
        and is_count(source)
        and source in runs
        and is_count(phase.get("round"))
        and is_count(phase.get("attempt"))
        and phase["attempt"] <= MAX_ATTEMPTS
    ):
        return None

    # A retry still points back to the opening run. Both must be successful weekly runs on main.
    for run in sorted({source, newest}):
        sent = json.loads(run_gh("api", f"repos/{{owner}}/{{repo}}/actions/runs/{run}"))
        if (
            sent["path"] != ".github/workflows/weekly-book-update.lock.yml"
            or sent["head_branch"] != "main"
            or sent["conclusion"] != "success"
            or sent["updated_at"] < pull["createdAt"]
        ):
            return None

    # Do not race a check, repeat an explicit cancellation or rely on a lack of artifacts alone.
    checks = json.loads(
        run_gh(
            "api", "repos/{owner}/{repo}/actions/workflows/book-gpu-verify.yaml/runs?branch=main&per_page=100"
        )
    )["workflow_runs"]
    if not checks or any(not check["conclusion"] for check in checks):
        return None
    latest = checks[0]
    if (
        latest["event"] != "workflow_run"
        or latest["conclusion"] != "startup_failure"
        or latest["created_at"] < sent["updated_at"]
    ):
        return None
    with tempfile.TemporaryDirectory() as folder:
        try:
            run_gh("run", "download", str(source), "-n", "safe-outputs-items", "-D", folder)
            items = (Path(folder) / "safe-output-items.jsonl").read_text().splitlines()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None  # an expired or missing receipt cannot establish ownership
    if any(
        item.get("type") == "create_pull_request"
        and item.get("status") == "success"
        and item.get("number") == pull["number"]
        for item in (json.loads(line) for line in items if line.strip())
    ):
        return phase
    return None


def waiting(pull):
    """What the timer does while a book pull request is open: hand its claims on again, or nothing."""
    named = f"#{pull['number']} ({pull['headRefName']})"
    off = {**OFF, "pr": pull["number"]}
    if not pull["isDraft"]:
        return {**off, "reason": f"{named} is open: its review first"}
    results = last_check(pull["number"])
    retryable = results is None or attempts_left(results)
    rejected = rejected_check(pull) if retryable else None
    if (
        rejected
        and results
        and (
            results["claims_run"] != rejected["claims_run"]
            or results.get("attempt", 1) >= rejected["attempt"]
        )
    ):
        rejected = None
    if rejected and rejected["attempt"] == MAX_ATTEMPTS:
        return {**off, "reason": f"{named}: the last GPU check failed to start, no attempts left"}
    if rejected or (results and retryable):
        reason = "failed to start" if rejected else "could use no GPU"
        results = rejected or results
        since, end = window(pull)
        attempt = results.get("attempt", 1) + 1
        return {
            **off,
            "phase": "recheck",
            "since": since.isoformat(),
            "until": end.isoformat(),
            "branch": pull["headRefName"],
            "round": results["round"],
            "attempt": attempt,
            "claims_run": results["claims_run"],
            "reason": f"the last GPU check of {named} {reason}: its claims go to one again, "
            f"{attempt} of {MAX_ATTEMPTS}",
        }
    found = (
        f"its last GPU check: {results.get('outcome') or 'no outcome kept'}"
        if results
        else "no GPU check of it is kept"
    )
    return {
        **off,
        "reason": f"{named} is open as a draft ({found}): it holds the next window until that is over",
    }


def phase(today=None, since=None):
    until = (today or utc_today()) - timedelta(days=1)
    pulls = book_pulls()
    opened = sorted((pull for pull in pulls if pull["state"] == "OPEN"), key=lambda pull: pull["number"])
    left = [pull for pull in opened if stuck(pull, until)]
    holding = [pull for pull in opened if pull not in left]
    if holding:
        return waiting(holding[-1])
    given = since is not None
    if given:
        source = "given"
    else:
        ends = [
            (window(pull)[1], f"#{pull['number']}, merged") for pull in pulls if pull["state"] == "MERGED"
        ]
        ends += [(window(pull)[1], f"#{pull['number']}, left a draft") for pull in left]
        finished = finished_windows()
        ends += [(end, f"run {run}, which changed nothing") for _, end, run in finished]
        starts = [window(pull)[0] for pull in pulls]
        lost = passed_over(pulls, finished)
        if lost:
            since, end = window(lost[0])
            until = min(until, end)
            source = f"where #{lost[0]['number']} did, closed unmerged after a later window was opened"
            given = True  # its week is over, however short it was
        elif ends:
            end, by = max(ends)
            since, source = (
                end + timedelta(days=1),
                f"the day after {end}, the newest finished window's end ({by})",
            )
        elif starts:
            since, source = min(starts), f"{min(starts)}, where the earliest unmerged window started"
        else:
            since, source = until - timedelta(days=FIRST_WINDOW_DAYS - 1), "seven days back"
    if since > until:
        return {
            **OFF,
            "reason": f"the window would start {since} ({source}), after {until}, the last day over",
        }
    if not given and (until - since).days < MAX_WINDOW_DAYS - 1:
        return {
            **OFF,
            "reason": f"the week is not over: the window would be {since} ({source}) to {until}",
        }
    if (until - since).days >= MAX_WINDOW_DAYS:
        until = since + timedelta(days=MAX_WINDOW_DAYS - 1)
        source += f"; it ends {MAX_WINDOW_DAYS} days on, and the next run goes on from there"
    return {
        **OFF,
        "phase": "open",
        "since": since.isoformat(),
        "until": until.isoformat(),
        "branch": f"{BRANCH_PREFIX}{since.isoformat()}_{until.isoformat()}",
        "round": 1,
        "attempt": 1,
        "reason": f"pull requests merged {since} to {until} (UTC); the window starts {source}",
    }


def update_phase(results):
    """The update of the open book pull request that the GPU check whose results these are was run for."""
    opened = [pull for pull in book_pulls() if pull["state"] == "OPEN"]
    pr, checked = results.get("pr"), results.get("round")
    match = [pull for pull in opened if pull["number"] == pr]
    if not match or not isinstance(checked, int):
        return {**OFF, "reason": f"the GPU check names #{pr}, which is no open book pull request"}
    if attempts_left(results):
        attempt = results.get("attempt", 1)
        return {
            **OFF,
            "pr": pr,
            "reason": f"GPU check {attempt} of {MAX_ATTEMPTS} of #{pr} could use no GPU: the timer hands its claims "
            "on again, and nothing is taken back yet",
        }
    since, until = window(match[0])
    statuses = [entry.get("status") for entry in results.get("claims", {}).values()]
    return {
        **OFF,
        "phase": "update",
        "since": since.isoformat(),
        "until": until.isoformat(),
        "branch": match[0]["headRefName"],
        "pr": pr,
        "round": checked + 1,
        "final": checked >= MAX_ROUNDS,
        "ready": results.get("outcome") in ("measured", "none"),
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
