"""Decide, before any agent runs, whether one wake resumes the shepherd for one run-on-safe run attempt.

    wake.py preflight --allowed-bot LOGIN [--allowed-bot LOGIN ...] [--pickup-seconds SECONDS]

preflight reads the event of a shepherd-wake run (GITHUB_EVENT_NAME, GITHUB_EVENT_PATH, GITHUB_ACTOR):
run-on-safe's workflow_run.completed, or the workflow_dispatch provision makes once it has submitted the
pod, whose inputs are exactly run_id and run_attempt, both strings: the attempt's queue timeout, due 6
hours after that dispatch, which the environment shepherd-queue-timeout of a job before preflight waits
out; one let through early for a request that still runs is refused. It reads GitHub
(GITHUB_API_URL, GITHUB_REPOSITORY, GITHUB_RUN_ID, GITHUB_RUN_ATTEMPT, GH_TOKEN), which names the issue
from the run's title, and appends to GITHUB_OUTPUT either `resume=true` with issue, run_id, attempt and
reason, or `resume=false`. A wake that no longer matters (another attempt, a request that no longer runs,
a runner that took its job, one already resumed) prints `not resumed: <why>` and exits 0; a malformed wake
or an actor that may not wake the shepherd prints `refused: <why>` and exits 1.

A queue timeout whose execute job a runner has been handed but has started no step of, or that is in
progress with no step started, may be one a runner lost and GitHub queued again: preflight reads it once
more after --pickup-seconds (default 120). Taken then, it is not resumed; otherwise it is.
"""

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import github_api  # noqa: E402
import run_on_safe  # noqa: E402

RUNNING = "shepherd:running"
QUEUE_TIMEOUT, COMPLETED = "queue_timeout", "completed"
DISPATCH_INPUTS = {"run_id", "run_attempt"}
RUN_ID = re.compile(r"[1-9][0-9]{0,19}")
RUN_ATTEMPT = re.compile(r"[1-9][0-9]{0,9}")
UTC_TIMESTAMP = re.compile(r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,6}))?Z")
PENDING_MINUTES = 360
PENDING_TIMEOUT = timedelta(minutes=PENDING_MINUTES)
QUEUE_TIMEOUT_ENVIRONMENT = "shepherd-queue-timeout"
PICKUP_SECONDS = 120.0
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


def parse_utc(text, name):
    """A timestamp in UTC as GitHub writes one, YYYY-MM-DDTHH:MM:SS[.ffffff]Z."""
    found = UTC_TIMESTAMP.fullmatch(text) if isinstance(text, str) else None
    if not found:
        raise RuntimeError(f"{name} {text!r} is not a UTC timestamp ending in Z")
    *fields, fraction = found.groups()
    return datetime(*map(int, fields), int((fraction or "0").ljust(6, "0")), tzinfo=timezone.utc)


def wake_from_dispatch(inputs):
    """The queue timeout provision dispatched: exactly a run's id and its attempt, both strings."""
    if not isinstance(inputs, dict) or set(inputs) != DISPATCH_INPUTS:
        raise Refused(f"the dispatch's inputs are not exactly {sorted(DISPATCH_INPUTS)}")
    run_id, attempt = inputs["run_id"], inputs["run_attempt"]
    if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
        raise Refused(f"run_id {run_id!r} is not a run's id")
    if not isinstance(attempt, str) or not RUN_ATTEMPT.fullmatch(attempt):
        raise Refused(f"run_attempt {attempt!r} is not a whole number of at least 1")
    return {"reason": QUEUE_TIMEOUT, "run_id": run_id, "attempt": int(attempt)}


def wake_from_event(name, event):
    if name == "workflow_run":
        run = event.get("workflow_run")
        if event.get("action") != "completed" or not isinstance(run, dict):
            raise Refused("the event is not a completed workflow run")
        run_id = whole_number(run.get("id"), "the run's id", 1)
        return {"reason": COMPLETED, "run_id": str(run_id),
                "attempt": whole_number(run.get("run_attempt"), "the run's attempt", 1)}  # fmt: skip
    if name == "workflow_dispatch":
        return wake_from_dispatch(event.get("inputs"))
    raise Refused(f"a {name} event does not wake the shepherd")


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


def check(wake, pickup_seconds):
    """The issue the wake resumes, once GitHub shows its run is still this repository's campaign on main at
    the wake's attempt, for a request that runs."""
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
    if wake["reason"] == QUEUE_TIMEOUT:
        check_due()
        if not check_execute_waits(wake, run):
            time.sleep(pickup_seconds)
            check_execute_waits(wake, check_run(wake), settled=True)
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


def check_due():
    """A queue timeout is due once 360 minutes have passed since this run of shepherd-wake was created, after
    provision dispatched it: the wait its environment holds it for, with no allowance for an earlier wake. A
    run let through early for a request that still runs is refused, loudly: the environment's wait timer is
    missing or too short."""
    this = github_api.get_github_json(f"/actions/runs/{os.environ['GITHUB_RUN_ID']}")
    due = parse_utc(this.get("created_at"), "this run's created_at") + PENDING_TIMEOUT
    if datetime.now(timezone.utc) < due:
        raise Refused(
            f"the queue timeout is due at {due.isoformat()}, not yet: configure the environment "
            f"{QUEUE_TIMEOUT_ENVIRONMENT} with a wait timer of {PENDING_MINUTES} minutes"
        )


def wake_title(wake):
    """The title of the run of shepherd-wake for a wake, which its run-name gives it: the wake's key."""
    return f"shepherd-wake {wake['run_id']}-{wake['attempt']} {wake['reason']}"


def check_not_resumed(wake):
    """No attempt of a run of shepherd-wake for the same run, attempt and reason, this run's earlier attempts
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


def check_execute_waits(wake, run, settled=False):
    """A queue timeout is due only while the attempt's campaign job has not been taken by its runner, which
    is so for a pod still pending and for one running whose runner never came online. True when the job
    waits with no runner; False when a runner was handed it but started no step, which a settled read
    takes as waiting too."""
    if run.get("status") == "completed":
        raise Stale(f"run {wake['run_id']} has completed")
    jobs = github_api.fetch_paginated_items(
        f"/actions/runs/{wake['run_id']}/attempts/{wake['attempt']}/jobs", "jobs"
    )[0]
    executes = run_on_safe.execute_jobs(jobs)
    job_name = run_on_safe.EXECUTE_JOB_NAME
    if len(executes) != 1:
        raise Stale(f"run {wake['run_id']} attempt {wake['attempt']} has {len(executes)} {job_name} jobs")
    (execute,) = executes
    status, runner = execute.get("status"), execute.get("runner_name") or execute.get("runner_id")
    started = run_on_safe.started_steps(execute)
    if started is None:
        raise RuntimeError(f"its {job_name} job's steps are not steps of a status GitHub lists")
    if started or status not in (*run_on_safe.WAITING_JOB_STATUSES, "in_progress"):
        raise Stale(f"its {job_name} job is {status} on runner"
                    f" {execute.get('runner_name')!r}, steps started {started}: its runner took it")  # fmt: skip
    if status in run_on_safe.WAITING_JOB_STATUSES and not runner:
        return True
    print(f"its {job_name} job is {status} on runner {execute.get('runner_name')!r} with no step"
          f" started{', still' if settled else ''}")  # fmt: skip
    return settled


def write_outputs(values):
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        output.writelines(f"{key}={value}\n" for key, value in values.items())


def preflight(allowed_bots, pickup_seconds):
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    try:
        wake = wake_from_event(os.environ["GITHUB_EVENT_NAME"], event)
        authorize(os.environ.get("GITHUB_ACTOR"), allowed_bots)
        issue = check(wake, pickup_seconds)
    except Refused as refused:
        print(f"refused: {refused}")
        write_outputs({"resume": "false"})
        return 1
    except Stale as stale:
        print(f"not resumed: {stale}")
        write_outputs({"resume": "false"})
        return 0
    print(f"resume #{issue}: run {wake['run_id']} attempt {wake['attempt']} {wake['reason']}")
    write_outputs({"resume": "true", "issue": issue, "run_id": wake["run_id"], "attempt": wake["attempt"],
                   "reason": wake["reason"]})  # fmt: skip
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("preflight")
    command.add_argument("--allowed-bot", action="append", required=True)
    command.add_argument("--pickup-seconds", type=float, default=PICKUP_SECONDS)
    args = parser.parse_args(argv)
    if not 0 <= args.pickup_seconds <= 300:
        parser.error("--pickup-seconds is not within 0 and 300")
    return preflight(set(args.allowed_bot), args.pickup_seconds)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"wake.py: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
