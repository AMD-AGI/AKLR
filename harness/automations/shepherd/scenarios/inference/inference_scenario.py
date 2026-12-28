"""An end-to-end step of an inference request: a round, the final acceptance, or that of its delivery."""

import json
import os
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.dispatch import can_write, is_asked_by_person
from common.github import Repository, as_code
from common.scenario import Scenario
from scenarios.inference.acceptance import Acceptance
from scenarios.inference.decision import METRICS, percent
from scenarios.inference.inference_round import InferenceRound
from scenarios.inference.inference_target import InferenceTarget
from scenarios.inference.simulation import SimulatedWorkload
from scenarios.inference.version import PREPARED
from scenarios.inference.workload_cli import WorkloadCli, check_workload

DECISIONS = {True: "kept", False: "dropped", None: "-"}
ACCURACY_CONFIG = Path(__file__).resolve().parents[5] / "benchmarks/accuracy/accuracy.yaml"


class InferenceScenario(Scenario[InferenceTarget]):
    title = "Inference end-to-end report"
    target_type = InferenceTarget
    max_targets = 1

    def check_plan(self, targets, inputs):
        (target,) = targets
        if target.simulate is None:
            check_workload(target)
            check_grant(target, inputs)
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
        """What was measured: each decision of a round, or each concurrency of the acceptance."""
        return [
            {
                "Measured": as_code(", ".join(trial["tested"])),
                "Decision": DECISIONS[trial["kept"]],
                "Why": as_code(trial["reason"]),
                **{metric: percent(trial["gains"].get(metric)) for metric in METRICS},
            }
            for trial in (result.details.get("trials", []) if result else [])
        ]


def check_grant(target, inputs):
    """Raise ValueError unless a person who may write to the repository named each setting with its value.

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
                if not has_word(text, name) or not has_word(text, value):
                    raise ValueError(f"the person who is said to allow {name}={value} did not write that")


def has_word(text, word):
    """Whether the text has the word as a whole: 0.9 is not in 0.95."""
    return re.search(rf"(?<![\w.]){re.escape(word)}(?![\w-]|\.\w)", text, re.ASCII) is not None


def check_accuracy(target):
    """Raise ValueError when the accuracy benchmark does not have the target's model."""
    import yaml  # not on every machine that reports

    model, hardware, framework, _ = target.workload.split("/")
    models = yaml.safe_load(ACCURACY_CONFIG.read_text())["models"]
    if framework not in models.get(model, {}).get("targets", {}).get(hardware, {}).get("frameworks", []):
        raise ValueError(f"benchmarks/accuracy/accuracy.yaml has no {model} on {hardware} with {framework}")


if __name__ == "__main__":
    sys.exit(InferenceScenario().main())
