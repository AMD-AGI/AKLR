"""Decide, before any agent runs, whether the end of one run-on-safe run attempt resumes the shepherd.

    wake.py preflight --allowed-bot LOGIN [--allowed-bot LOGIN ...]

preflight reads the event of a shepherd-wake run (GITHUB_EVENT_NAME, GITHUB_EVENT_PATH, GITHUB_ACTOR), which
is run-on-safe's workflow_run.completed and nothing else: an attempt ends however it ends, its pod's queue
deadline included, which the step budget of its job execute turns into its end. It reads GitHub
(GITHUB_API_URL, GITHUB_REPOSITORY, GITHUB_RUN_ID, GITHUB_RUN_ATTEMPT, GH_TOKEN), which names the issue from
the run's title, and appends to GITHUB_OUTPUT either `resume=true` with issue, run_id and attempt, or
`resume=false`. A wake that no longer matters (another attempt, a request that no longer runs, one already
resumed) prints `not resumed: <why>` and exits 0; a malformed wake, another event, or an actor that may not
wake the shepherd prints `refused: <why>` and exits 1.
"""

import argparse
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import github_api  # noqa: E402
import run_on_safe  # noqa: E402

RUNNING = "shepherd:running"
WRITERS = ("admin", "write")
WAKE_WORKFLOW = "shepherd-wake.yml"
# The shepherd's agent job as the run of shepherd-wake lists it: its job `resume` calls the shepherd.
RESUMED_JOB = "resume / agent"
DEDUP_WINDOW = timedelta(days=7)


class Stale(Exception):
    """A wake that must not resume the shepherd, with the reason why."""


class Refused(Exception):
    """A wake that is malformed, or whose actor may not wake the shepherd."""


def whole_number(value, name, least):
    if type(value) is not int or value < least:
        raise Refused(f"{name} is {value!r}, not a whole number of at least {least}")
    return value


def wake_from_event(name, event):
    """The run and attempt a completed run of run-on-safe names; any other event is refused."""
    run = event.get("workflow_run") if name == "workflow_run" else None
    if event.get("action") != "completed" or not isinstance(run, dict):
        raise Refused(f"a {name} event that is not a completed workflow run does not wake the shepherd")
    run_id = whole_number(run.get("id"), "the run's id", 1)
    return {"run_id": str(run_id), "attempt": whole_number(run.get("run_attempt"), "the run's attempt", 1)}


def authorize(actor, allowed_bots):
    """The actor of the wake is a bot this workflow allows that is installed on the repository, or a person
    who may write to it; the same rule gh-aw's activation applies to the shepherd it calls."""
    if not isinstance(actor, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*(?:\[bot\])?", actor):
        raise Refused(f"the actor {actor!r} is not a GitHub login")
    is_bot = actor.endswith("[bot]")
    if is_bot and actor not in allowed_bots:
        raise Refused(f"the bot {actor} may not wake the shepherd")
    try:
        found = github_api.get_github_json(f"/collaborators/{actor}/permission")
    except github_api.GitHubApiError as error:
        if error.code == 404:
            raise Refused(f"{actor} is not installed on or a collaborator of the repository") from None
        raise
    if not is_bot and found.get("permission") not in WRITERS:
        raise Refused(f"{actor} has {found.get('permission')} access, not write")


def check(wake):
    """The issue the wake resumes, once GitHub shows its run is still this repository's campaign on main at
    the wake's attempt, for a request that runs, and no earlier wake of that attempt resumed it."""
    run = check_run(wake)
    issue = run_on_safe.issue_number_from_title(run)
    if issue is None:
        raise Stale(f"run {wake['run_id']}'s title names no issue")
    # As the shepherd's own pass, a request that runs is an issue labeled so, closed or not.
    request = github_api.get_github_json(f"/issues/{issue}")
    if request.get("pull_request"):
        raise Stale(f"#{issue} is a pull request")
    if RUNNING not in [label.get("name") for label in request.get("labels", [])]:
        raise Stale(f"#{issue} does not have the label {RUNNING}")
    check_not_resumed(wake)
    return issue


def check_run(wake):
    """The wake's run, once it is still this repository's dispatched campaign on main at the wake's attempt."""
    repository = os.environ["GITHUB_REPOSITORY"]
    run = github_api.get_github_json(f"/actions/runs/{wake['run_id']}")
    if (run.get("head_repository") or {}).get("full_name") != repository:
        raise Stale(f"run {wake['run_id']} is not of {repository}'s own code")
    if run.get("path") != run_on_safe.WORKFLOW_PATH or run.get("event") != "workflow_dispatch":
        raise Stale(f"run {wake['run_id']} is not a dispatched run of {run_on_safe.WORKFLOW_PATH}")
    if run.get("head_branch") != "main":
        raise Stale(f"run {wake['run_id']} is on {run.get('head_branch')}, not main")
    if run.get("run_attempt") != wake["attempt"]:
        raise Stale(f"run {wake['run_id']} is at attempt {run.get('run_attempt')}, not {wake['attempt']}")
    return run


def wake_title(wake):
    """The title of the run of shepherd-wake for a wake, which its run-name gives it: the wake's key."""
    return f"shepherd-wake {wake['run_id']}-{wake['attempt']} completed"


def check_not_resumed(wake):
    """No attempt of a run of shepherd-wake for the same run and attempt, this run's earlier attempts
    included, ran the shepherd's agent and then ended in success, its safe outputs and memory written. Runs of
    one wake share a concurrency group, so every other has ended before this one asks."""
    since = (datetime.now(timezone.utc) - DEDUP_WINDOW).strftime("%Y-%m-%dT%H:%M:%SZ")
    runs, total, ended = github_api.fetch_paginated_items(
        f"/actions/workflows/{WAKE_WORKFLOW}/runs",
        "workflow_runs",
        {"created": f">={since}"},
        github_api.FILTERED_PAGES,
    )
    if (len(runs) < total) if isinstance(total, int) else not ended:
        raise RuntimeError(f"GitHub listed {len(runs)} of the runs of {WAKE_WORKFLOW} since {since}")
    this = (os.environ["GITHUB_RUN_ID"], int(os.environ["GITHUB_RUN_ATTEMPT"]))
    for earlier in runs:
        if earlier.get("display_title") != wake_title(wake):
            continue
        run_id = str(earlier["id"])
        jobs = github_api.fetch_paginated_items(f"/actions/runs/{run_id}/jobs", "jobs", {"filter": "all"})[0]
        resumed = {
            job.get("run_attempt")
            for job in jobs
            if job.get("name") == RESUMED_JOB and job.get("conclusion") == "success"
        }
        for attempt in sorted(number for number in resumed if (run_id, number) != this):
            found = github_api.get_github_json(f"/actions/runs/{run_id}/attempts/{int(attempt)}")
            if found.get("conclusion") == "success":
                raise Stale(f"run {run_id} attempt {attempt} of {WAKE_WORKFLOW} already resumed the shepherd")


def write_outputs(values):
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        output.writelines(f"{key}={value}\n" for key, value in values.items())


def preflight(allowed_bots):
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    try:
        wake = wake_from_event(os.environ["GITHUB_EVENT_NAME"], event)
        authorize(os.environ.get("GITHUB_ACTOR"), allowed_bots)
        issue = check(wake)
    except Refused as refused:
        print(f"refused: {refused}")
        write_outputs({"resume": "false"})
        return 1
    except Stale as stale:
        print(f"not resumed: {stale}")
        write_outputs({"resume": "false"})
        return 0
    print(f"resume #{issue}: run {wake['run_id']} attempt {wake['attempt']} completed")
    write_outputs({"resume": "true", "issue": issue, "run_id": wake["run_id"], "attempt": wake["attempt"]})
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("preflight")
    command.add_argument("--allowed-bot", action="append", required=True)
    args = parser.parse_args(argv)
    return preflight(set(args.allowed_bot))


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"wake.py: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
