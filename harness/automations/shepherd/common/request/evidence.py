"""Collects what Shepherd reads before it decides: how all Worker runs of a request stand, and what each run left."""

import argparse
import os
import re
from pathlib import Path

from common.github import Repository, as_code, table_lines
from common.request.dispatch import Request, rounds_by_issue
from common.request.facts import read_run
from common.request.snapshots import download_results
from common.request.worker_run import is_repair

# What a Worker recorded in detail: the artifact `traces`, or `traces-<target id>` where the targets of a run record
# their own. It is large, so only the newest of each Worker workflow is fetched.
TRACES = "traces"
TRACES_NAME = re.compile(rf"{TRACES}(-(?P<target>.+))?")
MAX_TRACES_SIZE = 4 * 2**30
# What a round of Shepherd uploaded for the later ones.
HANDOFF = "handoff"


def save_evidence(request, directory):
    """Save runs.md and, in a directory named by its id, each run's plan.json, report.md and results.

    The newest run of each Worker workflow that has traces has them there too, in traces/ or, for those of a target,
    in traces/<target id>/. A round of Shepherd has its handoff/.
    """
    for run in request.runs:
        for name in ("plan", "report"):
            artifact = run.find_artifact(name)
            if artifact and not artifact["expired"]:
                run.repository.download_artifact(artifact, directory / str(run.id))
        download_results(run.repository, run.id, directory / str(run.id) / "results")
    download_handoffs(request.repository, request.issue, directory)
    notes = save_traces(request.runs, directory)
    notes += [
        f"Only a person may start it again: {need}." for need in request.targets_that_need_a_person().values()
    ]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "runs.md").write_text("\n\n".join([*notes, *map(describe_run, request.runs)]) + "\n")


def download_handoffs(repository, issue, directory):
    """Save what each round of Shepherd left, as <run>/handoff/. The artifact has the directory handoff/ in it."""
    for shepherd_run in rounds_by_issue(repository)[issue]:
        for artifact in repository.list_artifacts(shepherd_run["id"]):
            if artifact["name"] == HANDOFF and not artifact["expired"]:
                repository.download_artifact(artifact, directory / str(shepherd_run["id"]))


def save_traces(runs, directory):
    """Save the newest traces of each Worker workflow. Returns which were not fetched: older ones do not replace them."""
    notes = []
    newest = {run.workflow: run for run in runs if trace_artifacts(run)}
    for run in newest.values():
        for target, traces in trace_artifacts(run):
            name = f"The traces of run {run.id}" + (f" for {target}" if target else "")
            if traces["expired"]:
                notes.append(f"{name} were not fetched: they have expired.")
            elif traces["size_in_bytes"] > MAX_TRACES_SIZE:
                size = traces["size_in_bytes"] / 2**30
                notes.append(f"{name} were not fetched: they have {size:.1f} GB.")
            else:
                run.repository.download_artifact(traces, directory / str(run.id) / TRACES / target)
    return notes


def trace_artifacts(run):
    """The run's artifacts with traces, each with the id of its target, which is empty for those of the whole run."""
    names = ((TRACES_NAME.fullmatch(artifact["name"]), artifact) for artifact in run.artifacts)
    return [(name["target"] or "", artifact) for name, artifact in names if name]


def describe_run(run):
    """How the run stands, with a row for each of its targets."""
    url = f"https://github.com/{run.repository.name}/actions/runs/{run.id}"
    repair = f", with the repair {run.commit[:9]} of the automation" if is_repair(run.branch) else ""
    lines = [f"**[Run {run.id}]({url})**, attempt {run.attempt}{repair}: {describe_status(run)}"]
    if run.targets:
        targets, _ = read_run(run)
        rows = [
            {
                "Target": as_code(target.id),
                "Now": as_code(target.stage),
                **{as_code(heading): as_code(value) for heading, value in target.columns.items()},
                "Reported (UTC)": as_code(target.reported_at),
            }
            for target in targets
        ]
        lines += ["", *table_lines(rows)]
    return "\n".join(lines)


def describe_status(run):
    """Whether the run works. How each target ended is in its own row."""
    if not run.is_finished:
        return "running"
    if run.refusal:
        return f"refused: {as_code(run.refusal)}"
    ending = "finished" if run.conclusion == "success" else run.conclusion
    return f"{ending} at {run.ended_at:%Y-%m-%d %H:%M} UTC"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue", required=True, type=int)
    parser.add_argument("--directory", required=True, type=Path)
    arguments = parser.parse_args()
    save_evidence(Request(Repository(os.environ["GITHUB_REPOSITORY"]), arguments.issue), arguments.directory)


if __name__ == "__main__":
    main()
