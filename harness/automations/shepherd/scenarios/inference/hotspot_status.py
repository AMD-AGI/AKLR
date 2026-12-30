"""Which run handles each hotspot of a request, so that no round of Shepherd ends with one forgotten.

python3 hotspot_status.py save --issue <issue> --output <file>
python3 hotspot_status.py check --status <file> --handoff <directory> [--targets <JSON array> ...]

A hotspot is handled while a run works on it or on its interface, and once the newest kernel run for it ended with a verdict. One
that was interrupted or broke down leaves it open.
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.github import Repository
from common.request.evidence import HANDOFF, download_handoffs
from common.request.facts import FINAL_OUTCOMES, read_run
from common.request.worker_run import parse_time, worker_runs

DIAGNOSIS = "hotspots.json"
# Why a hotspot is not worked on now, by its id. The reasons stand while a round only waits for runs. Any other round writes
# them anew: what a hotspot waited for may have ended.
DEFERRED = "deferred_hotspots.json"


def find_handoffs(evidence, name):
    """The files of that name that the rounds of Shepherd left, oldest first."""
    return sorted(evidence.glob(f"*/{HANDOFF}/{name}"), key=lambda file: int(file.parents[1].name))


def read_hotspot_ids(diagnosis):
    return [hotspot["id"] for hotspot in json.loads(diagnosis.read_text())["hotspots"]]


def is_interface(target):
    return isinstance(target.get("hotspot"), dict)


def get_hotspot_id(target):
    """The hotspot that a target is for, if any. A kernel's target has its id, an interface's the whole hotspot."""
    return target["hotspot"]["id"] if is_interface(target) else target.get("hotspot")


def is_running(run, since=None):
    """Whether the run works. One that ended after `since` counts: the round could not know of its end."""
    return not run.is_finished or (since is not None and run.ended_at > since)


def find_handled_hotspots(runs, since=None):
    """The run that handles each hotspot, by its id."""
    handled = {}
    for run in sorted(runs, key=lambda run: is_running(run, since)):
        works = is_running(run, since)
        # Of the interfaces only those that are worked on count.
        targets = [target for target in run.targets if works or not is_interface(target)]
        states = {} if works or not targets else {target.id: target.state for target in read_run(run)[0]}
        for target in filter(get_hotspot_id, targets):
            handled.pop(get_hotspot_id(target), None)
            if works:
                handled[get_hotspot_id(target)] = f"run {run.id} is running"
            elif states.get(target["id"]) in FINAL_OUTCOMES:
                handled[get_hotspot_id(target)] = f"run {run.id} ended as {states[target['id']]}"
    return handled


def save_status(repository, issue, output, shepherd_run_id=None):
    """Save the hotspots of the newest diagnosis, which are handled and which reasons still stand, as of the start of the
    run of Shepherd."""
    since = None
    if shepherd_run_id:
        since = parse_time(repository.get(f"actions/runs/{shepherd_run_id}")["run_started_at"])
    with tempfile.TemporaryDirectory() as directory:
        download_handoffs(repository, issue, Path(directory))
        diagnoses = find_handoffs(Path(directory), DIAGNOSIS)
        diagnosed = read_hotspot_ids(diagnoses[-1]) if diagnoses else []
        reasons = find_handoffs(Path(directory), DEFERRED)
        deferred = json.loads(reasons[-1].read_text()) if reasons else {}
    runs = worker_runs(repository, issue)
    if not any(is_running(run, since) for run in runs):
        deferred = {}
    status = {"diagnosed": diagnosed, "handled": find_handled_hotspots(runs, since), "deferred": deferred}
    output.write_text(json.dumps(status, indent=2) + "\n")


def find_forgotten_hotspots(status, handoff, targets):
    """The hotspots that no run handles, the targets do not dispatch and the round does not defer with a reason."""
    diagnosis, deferred = handoff / DIAGNOSIS, handoff / DEFERRED
    diagnosed = read_hotspot_ids(diagnosis) if diagnosis.is_file() else status["diagnosed"]
    only_waits = not targets and not diagnosis.is_file()
    reasons = status["deferred"] if only_waits else {}
    if deferred.is_file():
        reasons = json.loads(deferred.read_text())
    settled = {*status["handled"], *map(get_hotspot_id, targets)}
    settled |= {hotspot_id for hotspot_id, reason in reasons.items() if reason.strip()}
    return [hotspot_id for hotspot_id in diagnosed if hotspot_id not in settled]


def read_dispatched_targets(agent_output):
    """The targets that Shepherd asked gh-aw to dispatch."""
    items = json.loads(agent_output.read_text())["items"]
    plans = [item["inputs"]["targets"] for item in items if item["type"] == "dispatch_workflow"]
    return [target for plan in plans for target in json.loads(plan)]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    save = commands.add_parser("save", help="save which run handles each hotspot")
    save.add_argument("--issue", required=True, type=int)
    save.add_argument("--output", required=True, type=Path)
    save.add_argument("--shepherd-run", type=int, help="count what ended since this run started as running")
    check = commands.add_parser("check", help="fail when a hotspot was forgotten")
    check.add_argument("--status", required=True, type=Path)
    check.add_argument("--handoff", required=True, type=Path)
    check.add_argument("--targets", action="append", default=[], type=json.loads, metavar="JSON")
    check.add_argument("--agent-output", type=Path, help="gh-aw's file with what Shepherd asked for")
    arguments = parser.parse_args(argv)

    if arguments.command == "save":
        repository = Repository(os.environ["GITHUB_REPOSITORY"])
        save_status(repository, arguments.issue, arguments.output, arguments.shepherd_run)
        return
    targets = [target for plan in arguments.targets for target in plan]
    if arguments.agent_output:
        targets += read_dispatched_targets(arguments.agent_output)
    status = json.loads(arguments.status.read_text())
    if forgotten := find_forgotten_hotspots(status, arguments.handoff, targets):
        sys.exit(f"Dispatch these hotspots, or say in {DEFERRED} why not: {', '.join(forgotten)}")


if __name__ == "__main__":
    main()
