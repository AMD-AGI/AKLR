"""Which commit a run works on, and that an agent's branch cannot choose what runs with the job's rights."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd"))

from scenarios.kernel.workers.kernel.code_under_work import resolve_commit

BRANCH = "shepherd/inference-1"


class FakeRepository:
    """A branch at `tip` that left main at `fork`, with the blob of stack.json at each commit."""

    def __init__(self, stacks):
        self.answers = {
            f"git/ref/heads/{BRANCH}": {"object": {"sha": "tip"}},
            "compare/main...tip": {"merge_base_commit": {"sha": "fork"}},
            **{f"contents/stack.json?ref={commit}": {"sha": blob} for commit, blob in stacks.items()},
        }

    def get(self, path):
        return self.answers[path]


def test_without_a_branch_the_run_works_on_its_own_commit():
    assert resolve_commit(FakeRepository({}), "", "main") == "main"


def test_a_branch_is_resolved_to_its_commit():
    # main may have moved to another stack since the branch left it.
    assert (
        resolve_commit(FakeRepository({"fork": "old", "tip": "old", "main": "new"}), BRANCH, "main") == "tip"
    )


def test_a_branch_that_changes_the_stack_is_refused():
    with pytest.raises(ValueError, match="stack.json"):
        resolve_commit(FakeRepository({"fork": "old", "tip": "changed"}), BRANCH, "main")


@pytest.mark.parametrize(
    "branch",
    ["main", "shepherd/kernel-worker-1", "shepherd/inference-", "shepherd/inference-a/../../main",
     "fork:shepherd/inference-1", "refs/heads/shepherd/inference-1", "shepherd/inference-1\n"],
)  # fmt: skip
def test_only_the_work_branches_of_inference_requests_are_accepted(branch):
    with pytest.raises(ValueError, match="shepherd/inference-"):
        resolve_commit(FakeRepository({}), branch, "main")
