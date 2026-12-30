"""What GitHub knows of a request, as data. How it is shown is up to a template of dashboard.py."""

import json
import re
import tempfile
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from common.github import GitHubError
from common.request.snapshots import newest_snapshots
from common.request.worker_run import parse_time
from common.worker.result import Outcome

FINAL_OUTCOMES = [outcome.value for outcome in Outcome if outcome.is_final]
# The headings of comment.md, by which a comment of Shepherd is recognized.
QUESTION = "Decision needed"
ENDING = "Request finished"
NOTE_HEADING = re.compile(rf"^#+ ({QUESTION}|{ENDING}): (.+)$", re.MULTILINE)


@dataclass(frozen=True, kw_only=True)
class TargetFacts:
    """One target of one Worker run. A run that got no plan counts as one target with the name of its workflow."""

    id: str
    run: int
    url: str
    # The file name of the Worker workflow.
    workflow: str
    # The dispatcher's reason, and the target's fields as they were given.
    why: str = ""
    given: dict = field(default_factory=dict)
    # `running`, an Outcome, or `cancelled` or `refused` for a target that has none.
    state: str
    reason: str = ""
    # What the scenario last reported, and its Result's details.
    stage: str = ""
    columns: dict = field(default_factory=dict)
    reported_at: str = ""
    details: dict = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class Note:
    """A comment of Shepherd with one of the headings above."""

    text: str
    url: str


@dataclass(frozen=True, kw_only=True)
class RequestFacts:
    # Of every run, oldest first. A target that was dispatched again is there once for each run.
    targets: list
    # Why nothing new starts, or None.
    stop_reason: str | None = None
    # What Shepherd asked since a person last wrote, and the end that it reported.
    questions: list = field(default_factory=list)
    ending: Note | None = None
    read_at: str = ""


def read_request(request, cache):
    """The facts of the request. The directory `cache` keeps those of finished runs, which do not change."""
    cache.mkdir(parents=True, exist_ok=True)
    questions, ending = read_notes(request)
    return RequestFacts(
        targets=[target for run in request.runs for target in read_cached_run(run, cache)],
        stop_reason=request.stop_reason,
        questions=questions,
        ending=ending,
        read_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
    )


def read_notes(request):
    """The open questions, and the end of the request if nothing was asked after it."""
    questions, ending = [], None
    for comment in request.comments:
        heading = NOTE_HEADING.search(comment["body"])
        is_open = parse_time(comment["created_at"]) > request.asked_at
        if not heading or not is_open or comment["user"]["type"] != "Bot":
            continue
        note = Note(text=heading[2].strip(), url=comment["html_url"])
        if heading[1] == ENDING:
            questions, ending = [], note
        else:
            questions, ending = [*questions, note], None
    return questions, ending


def read_cached_run(run, cache):
    # Another attempt is another file.
    file = cache / f"{run.id}-{run.attempt}.json"
    if file.is_file():
        return [TargetFacts(**target) for target in json.loads(file.read_text())]
    targets, is_complete = read_run(run)
    if run.is_finished and is_complete:
        file.write_text(json.dumps([asdict(target) for target in targets]))
    return targets


def read_run(run):
    """The facts of the run's targets, and whether all of its snapshots could be read."""
    source = {
        "run": run.id,
        "url": f"https://github.com/{run.repository.name}/actions/runs/{run.id}",
        "workflow": Path(run.workflow).name,
        "why": (run.plan or {}).get("reason") or "",
    }
    refusal = run.refusal or (run.plan or {}).get("refused")
    if refusal:
        ids = sorted(run.target_ids) or [Path(run.workflow).stem]
        return [TargetFacts(**source, id=id, state="refused", reason=refusal) for id in ids], True
    # It has no targets while it is planned, or when planning broke down.
    given = {target["id"]: target for target in run.targets} or {Path(run.workflow).stem: {}}
    reports, results, is_complete = read_snapshots(run, given)
    targets = []
    for id, fields in given.items():
        report, result = reports.get(id, {}), results.get(id, {})
        state = find_state(run, result.get("outcome"), is_alone=len(given) == 1)
        reason = result.get("reason", "")
        if result and state == "failure" != result["outcome"]:
            reason = f"the run failed after its result: {reason}"
        facts = TargetFacts(
            **source,
            id=id,
            given=fields,
            state=state,
            reason=reason,
            stage=report.get("stage", ""),
            columns=report.get("columns", {}),
            reported_at=report.get("at", ""),
            details=result.get("details", {}),
        )
        targets.append(facts)
    return targets, is_complete


def find_state(run, outcome, is_alone):
    """The state of a target with the saved outcome, if any."""
    is_final = outcome in FINAL_OUTCOMES
    if not run.is_finished:
        # An interrupted one is run again by the next attempt.
        return outcome if is_final else "running"
    # Where the only target ended well and the run did not, what follows a result, such as its commit, broke down.
    if outcome and (run.conclusion == "success" or not (is_final and is_alone)):
        return outcome
    return "cancelled" if run.conclusion == "cancelled" else "failure"


def read_snapshots(run, target_ids):
    """What each target last reported, its saved result, and whether every snapshot could be read."""
    reports, results, is_complete = {}, {}, True
    for snapshot in newest_snapshots(run.artifacts):
        with tempfile.TemporaryDirectory() as directory:
            try:
                run.repository.download_artifact(snapshot, directory)
            except GitHubError as error:
                print(f"::warning::A snapshot of run {run.id} cannot be read: {error}")
                is_complete = False
                continue
            log = Path(directory, "progress.jsonl")
            # A job beside the targets reports none.
            for line in log.read_text(errors="replace").splitlines() if log.is_file() else []:
                # A machine that was lost may have left a line unfinished.
                with suppress(ValueError):
                    event = json.loads(line)
                    reports.setdefault(event["target"], {}).update(event)
            for id in target_ids:
                file = Path(directory, f"{id}.json")
                if file.is_file():
                    results[id] = json.loads(file.read_text())
    return reports, results, is_complete
