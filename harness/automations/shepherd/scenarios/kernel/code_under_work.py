"""Print the commit that a campaign works on: the run's own, or the present one of an inference request's work branch.

The plan job resolves it once, so that every job works on the same commit.
"""

import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.github import Repository

WORK_BRANCH = re.compile(r"shepherd/inference-[\w.-]+", re.ASCII)


def resolve_commit(repository, branch, own_commit):
    if not branch:
        return own_commit
    if not WORK_BRANCH.fullmatch(branch):
        raise ValueError(f"branch must be shepherd/inference-<name>: {branch!r}")
    commit = repository.get(f"git/ref/heads/{branch}")["object"]["sha"]
    # stack.json names the image and the AITER that run with the job's rights, so it has to come from main. The branch
    # stays on the stack it started from.
    fork = repository.get(f"compare/{own_commit}...{commit}")["merge_base_commit"]["sha"]
    stacks = {repository.get(f"contents/stack.json?ref={each}")["sha"] for each in (fork, commit)}
    if len(stacks) > 1:
        raise ValueError(f"{branch} changes stack.json")
    return commit


if __name__ == "__main__":
    branch = os.environ["CODE_BRANCH"]
    if branch and os.environ["DELIVER"] == "true":
        sys.exit("The kernels of a work branch are delivered with its inference request, not by this run")
    print(resolve_commit(Repository(os.environ["GITHUB_REPOSITORY"]), branch, os.environ["GITHUB_SHA"]))
