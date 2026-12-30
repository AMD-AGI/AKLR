"""Reads the snapshots of the results directory that publisher.cjs and the worker job saved."""

import argparse
import os
import re
import shutil
import tempfile
from pathlib import Path

from common.github import Repository

# A group of targets, or a job beside them with results of its own. A job that has ended saves the `final` one.
SNAPSHOT_NAME = re.compile(r"snapshot-(?P<group>[a-z0-9]+)-(?P<attempt>\d+)-(?P<version>\d+|final)")


def newest_snapshots(artifacts):
    """Each group's newest snapshot among a run's artifacts. A group that was not rerun keeps an earlier one."""
    newest = {}
    for artifact in artifacts:
        name = SNAPSHOT_NAME.fullmatch(artifact["name"])
        if not name or artifact["expired"]:
            continue
        version = float("inf") if name["version"] == "final" else int(name["version"])
        recency = (int(name["attempt"]), version)
        if name["group"] not in newest or recency > newest[name["group"]][0]:
            newest[name["group"]] = (recency, artifact)
    return [artifact for _, artifact in newest.values()]


def download_results(repository, run_id, directory):
    """Merge what all of the run's groups saved in their results directories into the directory."""
    for snapshot in newest_snapshots(repository.list_artifacts(run_id)):
        merge_artifact(repository, snapshot, directory)


def merge_artifact(repository, artifact, directory, subdirectory="."):
    """Copy the artifact's subdirectory into the directory."""
    with tempfile.TemporaryDirectory() as downloaded:
        repository.download_artifact(artifact, downloaded)
        source = Path(downloaded, subdirectory)
        if source.is_dir():
            # Every group has a progress log of the same name.
            ignored = shutil.ignore_patterns("progress.jsonl")
            shutil.copytree(source, directory, ignore=ignored, dirs_exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    results = commands.add_parser("results", help="download the results of a run")
    results.add_argument("--run", required=True)
    results.add_argument("--directory", required=True, type=Path)
    arguments = parser.parse_args()
    download_results(Repository(os.environ["GITHUB_REPOSITORY"]), arguments.run, arguments.directory)


if __name__ == "__main__":
    main()
