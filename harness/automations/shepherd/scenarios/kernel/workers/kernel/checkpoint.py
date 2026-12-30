"""What a target leaves for a later run of its request to continue from, and how that run finds it.

A checkpoint lies in the results directory, so it is published with the progress and is not lost with the machine. The plan
job of a later run downloads the checkpoints of the runs before it into checkpoints/:

    python checkpoint.py --issue 42
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from common.github import GitHubError, Repository
from common.request.snapshots import merge_artifact, newest_snapshots
from common.request.worker_run import worker_runs
from common.worker.reporter import ProgressReporter, directory_from_environment, replace_file

CHECKPOINTS = "checkpoints"


def write_checkpoint(target_id, state, file=None):
    """Save what a later attempt or run needs to continue the target, and publish it.

    `file` is moved into the checkpoint. It must lie in the results directory, with the suffix `.tmp` until then.
    """
    progress = ProgressReporter()
    if not progress.results:
        return
    checkpoint = progress.results / CHECKPOINTS / f"{target_id}.json"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if file:
        os.replace(file, checkpoint.with_suffix(".data"))
    replace_file(checkpoint, json.dumps(state))
    progress.publish(target_id)


def read_checkpoint(target_id):
    """The state and the path of the file in the target's newest checkpoint, of this run or else an earlier one, or None.

    The caller checks whether it can still be used.
    """
    results = ProgressReporter().results
    earlier = directory_from_environment("SHEPHERD_EARLIER_CHECKPOINTS")
    for directory in (results / CHECKPOINTS if results else None, earlier):
        if directory and (directory / f"{target_id}.json").is_file():
            checkpoint = directory / f"{target_id}.json"
            return json.loads(checkpoint.read_text()), checkpoint.with_suffix(".data")
    return None


def download_checkpoints(runs, directory):
    """Merge the checkpoints of the runs, given oldest first, so that each target keeps its newest."""
    directory.mkdir(exist_ok=True)
    for run in runs:
        for snapshot in newest_snapshots(run.artifacts):
            try:
                merge_artifact(run.repository, snapshot, directory, CHECKPOINTS)
            except GitHubError as error:
                print(f"::warning::A snapshot of run {run.id} is not used: {error}")


def main():
    parser = argparse.ArgumentParser(
        description="Download the checkpoints of earlier runs into checkpoints/."
    )
    parser.add_argument("--issue", required=True, type=int)
    issue = parser.parse_args().issue
    run_id = int(os.environ["GITHUB_RUN_ID"])
    runs = worker_runs(Repository(os.environ["GITHUB_REPOSITORY"]), issue)
    download_checkpoints([run for run in runs if run.id < run_id], Path(CHECKPOINTS))


if __name__ == "__main__":
    main()
