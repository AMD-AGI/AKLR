"""An end-to-end step of an inference request: a round, the final acceptance, or that of its delivery."""

import json
import os
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from common.github import Repository, as_code
from common.request.dispatch import can_write, is_asked_by_person
from common.worker.base import Worker
from scenarios.inference.acceptance.decision import judged_metrics
from scenarios.inference.acceptance.final import Acceptance
from scenarios.inference.acceptance.metrics import label, measurement, percent
from scenarios.inference.workers.inference.round import InferenceRound
from scenarios.inference.workers.inference.simulation import SimulatedWorkload
from scenarios.inference.workers.inference.target import InferenceTarget
from scenarios.inference.workers.version import PREPARED
from scenarios.inference.workers.workload import WorkloadCli, check_accuracy, check_workload

DECISIONS = {True: "kept", False: "dropped", None: "-"}
# How a person allows a setting with any value: a line of its own in the issue or the comment.
ANY_VALUE = r"^[ \t]*/shepherd allow[ \t]+{name}[ \t\r]*$"


class InferenceWorker(Worker[InferenceTarget]):
    title = "Inference end-to-end report"
    target_type = InferenceTarget

    def check_plan(self, targets, inputs):
        # Every end-to-end step has the id `e2e`, and the ids of a run differ: each step starts from the version that
        # the one before left.
        (target,) = targets
        if target.simulate is None:
            check_workload(target)
            check_grant(target, inputs)
            check_limits(target, inputs)
            if target.mode != "round":
                check_accuracy(target)

    def run_target(self, target):
        state = json.loads((PREPARED / "state.json").read_text())
        step = InferenceRound if target.mode == "round" else Acceptance
        if target.simulate is not None:
            return step(target, state, SimulatedWorkload(target, state)).run()
        with tempfile.TemporaryDirectory(prefix="aklr-inference-") as directory:
            return step(target, state, WorkloadCli(target, Path(directory))).run()

    def report_columns(self, target, result):
        details = result.details if result else {}
        return {
            "Round": details.get("round", "-"),
            "Gain": percent(details.get("gain")),
            "Total gain": percent(details.get("total_gain")),
            "Goal": percent(target.goal) if target.goal is not None else "as much as possible",
        }

    def report_details(self, target, result):
        """What was measured: the baseline, each decision of a round, or each concurrency of the acceptance."""
        details = result.details if result else {}
        judged = judged_metrics(target.metric, target.limits)
        baseline = []
        if target.mode == "round" and "baseline" in details:
            noise = details["noise"].get(target.metric)
            baseline.append(
                {
                    "Measured": "baseline",
                    "Decision": "-",
                    "Why": f"the noise of {label(target.metric)} is {'unknown' if noise is None else f'{noise:.1%}'}",
                    **{label(name): measurement(name, details["baseline"].get(name)) for name in judged},
                    "Also worse": "-",
                }
            )
        trials = [
            {
                "Measured": as_code(", ".join(trial["tested"])),
                "Decision": DECISIONS[trial["kept"]],
                "Why": as_code(trial["reason"]),
                **{label(name): percent(trial["gains"].get(name)) for name in judged},
                "Also worse": as_code(describe_gains(trial["also_worse"])) if trial["also_worse"] else "-",
            }
            for trial in details.get("trials", [])
        ]
        return baseline + trials


def describe_gains(gains):
    return ", ".join(f"{name} {percent(gain)}" for name, gain in gains.items())


def check_grant(target, inputs):
    """Raise ValueError unless a person who may write to the repository named each setting with its value, or allowed
    it with any value by a line `/shepherd allow <name>`.

    A person who dispatches the run grants its settings by that.
    """
    if not target.settings or is_asked_by_person(inputs):
        return
    repository, issue = Repository(os.environ["GITHUB_REPOSITORY"]), f"issues/{inputs['issue']}"
    if target.granted_by is None:
        source = repository.get(issue)
    else:
        comments = repository.list(f"{issue}/comments?per_page=100")
        source = next((comment for comment in comments if comment["id"] == target.granted_by), None)
    if not source or source["user"]["type"] != "User" or not can_write(repository, source["user"]["login"]):
        raise ValueError("granted_by must be a comment on this issue by a person with write permission")
    text = f"{source.get('title', '')}\n{source['body']}"
    for setting in target.settings:
        for values in setting.values():
            for name, value in values.items():
                is_any = re.search(ANY_VALUE.format(name=re.escape(name)), text, re.MULTILINE)
                if not is_any and not (has_word(text, name) and has_word(text, value)):
                    raise ValueError(f"the person who is said to allow {name}={value} did not write that")


def check_limits(target, inputs):
    """Raise ValueError unless each limit quotes the issue or a comment of a person who may write to the repository.

    Shepherd may not decide by itself what the goal may cost.
    """
    if not target.limits or is_asked_by_person(inputs):
        return
    repository, issue = Repository(os.environ["GITHUB_REPOSITORY"]), f"issues/{inputs['issue']}"
    posts = [repository.get(issue), *repository.list(f"{issue}/comments?per_page=100")]
    for name, limit in target.limits.items():
        authors = {
            post["user"]["login"]
            for post in posts
            if post["user"]["type"] == "User" and limit["said"] in f"{post.get('title', '')}\n{post['body']}"
        }
        if not any(can_write(repository, author) for author in authors):
            raise ValueError(f"no person with write permission said {limit['said']!r}, the limit of {name}")


def has_word(text, word):
    """Whether the text has the word as a whole: 0.9 is not in 0.95."""
    return re.search(rf"(?<![\w.]){re.escape(word)}(?![\w-]|\.\w)", text, re.ASCII) is not None


if __name__ == "__main__":
    sys.exit(InferenceWorker().main())
