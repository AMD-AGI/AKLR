"""When a Worker may start, which Shepherd starts its next round and when, and how a person stops a request.

A Worker is a background task of Shepherd. It may start unless

1. a run is working on one of its targets,
2. one of its targets failed 3 times in a row, or was cancelled on GitHub's page, since a person last wrote, or
3. a person stopped the request, or closed its issue.

Every new commit of a repair of the automation starts the count of failures anew.

Every scenario has a Shepherd of its own, the workflow `<scenario>-orchestrator`, and an issue names its scenario by the label
`shepherd-<scenario>`. An issue with no such label, or with several, goes to the triage, the workflow `shepherd`, which sets the label.

A Shepherd keeps one session for each issue, and a round continues that of the round before. The session is chosen when the
round is dispatched, so none is dispatched while another one runs: its end looks for what it has not seen.

gh-aw's concurrency only queues requests, its skip-if-match searches only issues and pull requests, and its work queue
accepts only gh-aw workflows as Workers and cannot be used together with the Ledger.
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from functools import cached_property
from itertools import takewhile
from pathlib import Path

from common.github import GitHubError, Repository, set_output
from common.request.worker_run import (
    MAIN,
    TRIAGE,
    is_repair,
    parse_time,
    read_target_ids,
    recent_runs,
    scenario_shepherds,
    shepherd_workflows,
    worker_runs,
)

COMMAND = "/shepherd"
# The App, as which the triage sets the label of a scenario. The `bots` of the Shepherds name it too.
APP = "aklr-shepherd[bot]"
STOP = "/shepherd stop"
MAX_FAILURES = 3
# How often Shepherd is started again for the same news when it fails itself.
MAX_ROUNDS = 3
# gh-aw's name for the artifact with the session of a run of a Shepherd.
SESSION_ARTIFACT = "durable-shepherd-"
# How long GitHub may take to list a run that was just dispatched.
LISTING_SECONDS = 60
BEGINNING = datetime.min.replace(tzinfo=timezone.utc)


class Request:
    """The request of an issue: its Worker runs, oldest first, and what people last said about it."""

    def __init__(self, repository, issue, runs=None):
        self.repository = repository
        self.issue = issue
        self.runs = worker_runs(repository, issue) if runs is None else runs

    @cached_property
    def thread(self):
        """GitHub's data of the issue or pull request."""
        return self.repository.get(f"issues/{self.issue}")

    @cached_property
    def comments(self):
        """GitHub's data of all comments, oldest first."""
        return self.repository.list(f"issues/{self.issue}/comments?per_page=100")

    @cached_property
    def stop_reason(self):
        """Why nothing may be dispatched for the request, or None."""
        if self.thread["state"] != "open":
            return f"#{self.issue} is closed"
        is_stopped = bool(self._commands) and is_stop(self._commands[-1])
        return (
            f"a person stopped the request; `{COMMAND}` and what to do continues it" if is_stopped else None
        )

    def find_refusal(self, target_ids, run_id=None, is_asked_by_person=False, branch=MAIN, commit=None):
        """Why no Worker may start on the targets, or None. `run_id` is the run that asks, if it exists already.

        `branch` and `commit` are the automation that it runs.
        """
        if self.stop_reason:
            return self.stop_reason
        for run in self.runs:
            shared = ", ".join(sorted(target_ids & run.target_ids))
            if shared and run.id != run_id and not run.is_finished:
                return f"run {run.id} is working on {shared}"
        if is_asked_by_person:
            return None
        needs = (self._need_of_person(target_id, branch, commit) for target_id in sorted(target_ids))
        return next(filter(None, needs), None)

    def targets_that_need_a_person(self):
        """Why Shepherd may not dispatch a target again, by its id."""
        target_ids = set().union(*(run.target_ids for run in self.runs))
        needs = {target_id: self._need_of_person(target_id) for target_id in sorted(target_ids)}
        return {target_id: need for target_id, need in needs.items() if need}

    def _need_of_person(self, target_id, branch=MAIN, commit=None):
        # A run that failed before it had a plan may have been on any target.
        ended = [
            run
            for run in self.runs
            if run.is_finished
            and run.ended_at > self.asked_at
            and not run.refusal
            and (target_id in run.target_ids or not run.target_ids)
        ]
        newest_first = sorted(ended, key=lambda run: run.ended_at, reverse=True)
        if newest_first and self._was_cancelled_on_github(newest_first[0]):
            return f"run {newest_first[0].id} on {target_id} was cancelled on GitHub or by a time limit"
        failures = list(takewhile(lambda run: run.conclusion != "success", newest_first))
        if is_repair(branch):
            failures = [run for run in failures if run.commit == commit]
        return f"{target_id} failed {len(failures)} times in a row" if len(failures) >= MAX_FAILURES else None

    def _was_cancelled_on_github(self, run):
        stops = [parse_time(command["created_at"]) for command in self._commands if is_stop(command)]
        was_stopped = any(run.started_at <= stop <= run.ended_at for stop in stops)
        return run.conclusion == "cancelled" and not was_stopped

    @cached_property
    def _commands(self):
        """The `/shepherd` comments of people who may write to the repository, oldest first."""
        comments = [
            comment
            for comment in self.comments
            if comment["user"]["type"] == "User" and comment["body"].split()[:1] == [COMMAND]
        ]
        logins = {comment["user"]["login"] for comment in comments}
        writers = {login for login in logins if can_write(self.repository, login)}
        return [comment for comment in comments if comment["user"]["login"] in writers]

    @property
    def last_ask(self):
        """The newest comment in which a person asked for something, or None."""
        return next((command for command in reversed(self._commands) if not is_stop(command)), None)

    @property
    def asked_at(self):
        """When a person last asked for something, which starts the count of failures anew."""
        return parse_time(self.last_ask["created_at"]) if self.last_ask else BEGINNING


def is_stop(comment):
    return comment["body"].strip().startswith(STOP)


def can_write(repository, login):
    try:
        return repository.get(f"collaborators/{login}/permission")["permission"] in ("admin", "write")
    except GitHubError as error:
        if "HTTP 404" in str(error):
            return False
        raise


def is_asked_by_person(inputs):
    """Whether a person dispatched the Worker with these inputs, and not Shepherd."""
    # gh-aw names the run that dispatched this one, and lets no agent change it.
    return not json.loads(inputs.get("aw_context") or "{}").get("run_id")


def admit_worker(repository):
    """Admit the current run, described by its inputs, or save why not in refused.txt."""
    inputs = json.loads(os.environ["INPUTS"])
    if not inputs.get("issue"):
        # A trial that a person dispatched. It belongs to no request.
        return
    request = Request(repository, int(inputs["issue"]))
    run_id = int(os.environ["GITHUB_RUN_ID"])
    refusal = request.find_refusal(
        read_target_ids(inputs["targets"]),
        run_id,
        is_asked_by_person(inputs),
        os.environ["GITHUB_REF_NAME"],
        os.environ["GITHUB_SHA"],
    )
    if refusal:
        Path("refused.txt").write_text(refusal)
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
            summary.write(f"Refused: {refusal}.\n")
        # actions/plan still has to save the reason before it ends the job.
        set_output("refused", True)


def choose_shepherd(labels):
    """The Shepherd of the scenario that the issue's labels name. The triage, when they name none or several."""
    shepherds = scenario_shepherds()
    named = sorted(shepherds[label] for label in set(labels) & set(shepherds))
    return named[0] if len(named) == 1 else TRIAGE


def ask_shepherd(repository, event):
    """Start a round for a label or the comment of a person, unless one is running: its end finds the comment."""
    issue = event["issue"]["number"]
    label = event.get("label", {}).get("name", "")
    if label and label not in (TRIAGE, *scenario_shepherds()):
        return
    sender = event["sender"]
    if sender.get("type", "User") == "User":
        context = describe_person(sender["login"], event["issue"], event.get("comment"), label)
    elif sender["login"] == APP:
        # The triage set the label, for the person who asked.
        context = describe_last_ask(Request(repository, issue, runs=[]))
    else:
        return
    shepherd = choose_shepherd(label["name"] for label in event["issue"].get("labels", []))
    rounds = rounds_of(rounds_by_issue(repository)[issue], shepherd)
    if not has_running_round(rounds):
        start_round(repository, issue, shepherd, rounds, context)


def describe_person(login, thread, comment=None, label=""):
    """The person whom a round answers. From it gh-aw checks the permission and refuses a fork's pull request."""
    return {
        "actor": login,
        "command_name": COMMAND.strip("/"),
        "trigger_label": label,
        "item_type": "pull_request" if "pull_request" in thread else "issue",
        "item_number": str(thread["number"]),
        "comment_id": str(comment["id"]) if comment else "",
    }


def describe_last_ask(request):
    """The person who last asked for something. Nobody, when the request began with a label."""
    ask = request.last_ask
    return describe_person(ask["user"]["login"], request.thread, ask) if ask else {}


def wake_shepherd(repository):
    """Start a round of its Shepherd on every issue that has news for it. Returns the errors.

    All recent runs are checked, not only the one that just ended, which makes up for lost events.
    """
    runs = worker_runs(repository)
    errors = []
    # Runs that a person dispatched on an issue that Shepherd never worked on are the person's.
    for issue, rounds in rounds_by_issue(repository).items():
        request = Request(repository, issue, [run for run in runs if run.issue == issue])
        try:
            shepherd = choose_shepherd(label["name"] for label in request.thread.get("labels", []))
            rounds = rounds_of(rounds, shepherd)
            if has_running_round(rounds) or request.stop_reason or not has_news(request, rounds):
                continue
            start_round(repository, issue, shepherd, rounds, describe_last_ask(request))
        except GitHubError as error:
            errors.append(f"#{issue}: {error}")
    return errors


def rounds_by_issue(repository):
    """GitHub's data of the recent runs of the triage and of every Shepherd, by issue. `shepherd` names the workflow."""
    rounds = defaultdict(list)
    for shepherd in shepherd_workflows():
        for issue, data in recent_runs(repository, f"{shepherd}.lock.yml"):
            rounds[issue].append({**data, "shepherd": shepherd})
    return rounds


def rounds_of(rounds, shepherd):
    return [shepherd_run for shepherd_run in rounds if shepherd_run["shepherd"] == shepherd]


def has_running_round(rounds):
    return any(shepherd_run["status"] != "completed" for shepherd_run in rounds)


def has_news(request, rounds):
    """Whether a Worker ended or a person wrote after the newest successful round began, which may not have seen it."""
    answered = [shepherd_run for shepherd_run in rounds if shepherd_run["conclusion"] == "success"]
    newest = max(answered, key=lambda shepherd_run: shepherd_run["id"], default=None)
    seen_until = find_start_time(request.repository, newest) if newest else BEGINNING
    # Shepherd learned the reason of a refusal, if there was one, before it dispatched.
    ends = [run.ended_at for run in request.runs if run.is_finished and not run.refusal]
    unseen = [time for time in [*ends, request.asked_at] if time > seen_until]
    if not unseen:
        return False
    tries = [run for run in rounds if parse_time(run["created_at"]) > max(unseen)]
    return len(tries) < MAX_ROUNDS


def find_start_time(repository, shepherd_run):
    """When the round's first job started. It may have waited until then."""
    jobs = repository.list(f"actions/runs/{shepherd_run['id']}/jobs?per_page=100", "jobs")
    return min(parse_time(job["started_at"]) for job in jobs if job["started_at"])


def start_round(repository, issue, shepherd, rounds, context):
    """Dispatch the Shepherd with its session of the issue, and wait until GitHub lists the run. `rounds` are its own.

    Without `aw_context` gh-aw would continue the newest session of any issue, and without `continuation_run_id` it
    starts a new one.
    """
    session = find_session(repository, rounds)
    if session:
        context = {**context, "continuation_run_id": str(session)}
    inputs = {"issue": str(issue), "aw_context": json.dumps(context)}
    workflow = f"{shepherd}.lock.yml"
    repository.send("POST", f"actions/workflows/{workflow}/dispatches", {"ref": MAIN, "inputs": inputs})
    deadline = time.monotonic() + LISTING_SECONDS
    while count_rounds(repository, workflow, issue) <= len(rounds) and time.monotonic() < deadline:
        time.sleep(5)


def count_rounds(repository, workflow, issue):
    return sum(run_issue == issue for run_issue, _ in recent_runs(repository, workflow))


def find_session(repository, rounds):
    """The newest successful round that has a session to continue, or None to start a new one."""
    newest_first = sorted(rounds, key=lambda shepherd_run: shepherd_run["id"], reverse=True)
    for shepherd_run in newest_first:
        if shepherd_run["conclusion"] == "success" and has_session(repository, shepherd_run):
            return shepherd_run["id"]
    return None


def has_session(repository, shepherd_run):
    artifacts = repository.list_artifacts(shepherd_run["id"])
    return any(item["name"].startswith(SESSION_ARTIFACT) and not item["expired"] for item in artifacts)


def cancel_runs(repository, issue):
    """Cancel the Worker runs of the issue. Returns the errors."""
    errors = []
    for run in worker_runs(repository, issue):
        if not run.is_finished:
            try:
                repository.send("POST", f"actions/runs/{run.id}/cancel", {})
            except GitHubError as error:
                errors.append(f"run {run.id}: {error}")
    return errors


def stop_request(repository, issue, comment):
    """Cancel the runs of the issue. The comment itself keeps new ones from starting."""
    author = comment["user"]["login"]
    if not can_write(repository, author):
        sys.exit(f"{author} has no write permission")
    errors = cancel_runs(repository, issue)
    if errors:
        reply = f"@{author} Nothing new starts, but GitHub did not cancel {'; '.join(errors)}."
        repository.send("POST", f"issues/{issue}/comments", {"body": reply})
    else:
        repository.send("POST", f"issues/comments/{comment['id']}/reactions", {"content": "+1"})


def main():
    parser = argparse.ArgumentParser(description="Decide what may start, and what is stopped.")
    parser.add_argument("command", choices=["admit-worker", "ask", "wake", "stop"])
    command = parser.parse_args().command
    repository = Repository(os.environ["GITHUB_REPOSITORY"])
    if command == "admit-worker":
        admit_worker(repository)
        return
    if command == "wake":
        sys.exit("\n".join(wake_shepherd(repository)) or None)
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    if command == "ask":
        ask_shepherd(repository, event)
    elif command == "stop":
        issue = event["issue"]["number"]
        if "comment" in event:
            stop_request(repository, issue, event["comment"])
        else:
            # The issue was closed, which keeps new runs from starting.
            sys.exit("\n".join(cancel_runs(repository, issue)) or None)


if __name__ == "__main__":
    main()
