"""The shared code, driven by a scenario that only declares a target field and a report column."""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd"))

from common.reporter import ProgressReporter
from common.result import Outcome, Result
from common.scenario import Scenario
from common.target import Target


@dataclass(frozen=True, kw_only=True)
class ExampleTarget(Target):
    model: str


class ExampleScenario(Scenario[ExampleTarget]):
    """Ends each target as `endings` says, by its id."""

    title = "Example report"
    target_type = ExampleTarget

    def __init__(self, **endings):
        self.endings = endings

    def run_target(self, target):
        outcome, reason, *details = self.endings[target.id]
        if outcome == Outcome.FAILURE:
            raise RuntimeError(reason)
        return Result(target=target, outcome=outcome, reason=reason, details=dict(details))

    def report_columns(self, target, result):
        return {"Throughput": result.details.get("throughput", "-") if result else "-"}


def run(**endings):
    return ExampleScenario(**endings).main(["run"])


@pytest.fixture
def job(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_SHA", "a" * 40)
    monkeypatch.setenv("GITHUB_WORKFLOW", "example-worker")
    monkeypatch.setenv("GITHUB_RUN_ID", "456")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    monkeypatch.setenv("SHEPHERD_RESULTS", str(tmp_path / "results"))
    return tmp_path


def dispatch(monkeypatch, targets, **inputs):
    monkeypatch.setenv("INPUTS", json.dumps({"issue": "7", "targets": json.dumps(targets), **inputs}))
    ExampleScenario().main(["plan"])


def outputs(job):
    text = (job / "output").read_text()
    (job / "output").unlink()
    return {name: json.loads(value) for name, value in (line.split("=", 1) for line in text.splitlines())}


def report(job):
    ExampleScenario().main(["report"])
    return outputs(job)["achieved"], (job / "report.md").read_text()


def test_a_scenario_plans_runs_resumes_and_reports(job, monkeypatch):
    dispatch(monkeypatch, [{"id": "one", "model": "m"}, {"id": "two", "model": "m"}], reason="two\nlines")
    jobs = outputs(job)["matrix"]["include"]
    assert [(entry["group"], [target["id"] for target in entry["targets"]]) for entry in jobs] == [
        (0, ["one"]),
        (1, ["two"]),
    ]
    assert json.loads((job / "plan.json").read_text())["issue"] == "7"
    monkeypatch.setenv("GROUP_TARGETS", json.dumps([entry["targets"][0] for entry in jobs]))
    one, two = (Outcome.SUCCESS, "done", ("throughput", 1500)), (Outcome.INTERRUPTED, "paused")
    # The failure of one target leaves the others running.
    assert run(one=(Outcome.FAILURE, "the GPU is gone"), two=two) == 1
    assert "| one | failure | - | `the GPU is gone` |\n" in report(job)[1]
    assert ProgressReporter().load_checkpoint("two") is None
    monkeypatch.setenv("SHEPHERD_EARLIER_CHECKPOINTS", str(job / "checkpoints"))
    (job / "checkpoints").mkdir()
    (job / "checkpoints/two.json").write_text('{"round": 1}')
    assert ProgressReporter().load_checkpoint("two")[0] == {"round": 1}
    ProgressReporter().save_checkpoint("two", {"round": 3})
    assert ProgressReporter().load_checkpoint("two")[0] == {"round": 3}
    assert run(one=one, two=two) == 0
    achieved, text = report(job)
    assert not achieved
    assert "- Why: `two lines`\n" in text
    assert (
        "| Target | Status | Throughput | Why it ended |\n| --- | --- | --- | --- |\n"
        "| one | success | 1500 | `done` |\n" in text
    )
    assert "| two | interrupted | - | `paused` |\n" in text
    command = 'gh workflow run example-worker.yml -f issue=7 -f targets=\'[{"id":"two","model":"m"}]\''
    assert f"To run the unfinished targets again, from their last checkpoints: `{command}`." in text

    # A rerun has only the unfinished target to run.
    assert run(two=(Outcome.UNMET, "too slow")) == 0
    achieved, text = report(job)
    assert (achieved, "| two | unmet | - | `too slow` |\n" in text) == (False, True)
    assert "To run the targets again" in text
    assert run() == 0

    events = [json.loads(line) for line in (job / "results/progress.jsonl").read_text().splitlines()]
    assert [(event["target"], event["stage"]) for event in events if "stage" in event] == [
        ("one", "failure, the GPU is gone"),
        ("two", "interrupted, paused"),
        ("one", "success, done"),
        ("two", "interrupted, paused"),
        ("two", "unmet, too slow"),
    ]


def test_a_plan_that_the_scenario_refuses_starts_nothing(job, monkeypatch):
    def check_plan(self, targets, inputs):
        raise ValueError("no node fits")

    monkeypatch.setattr(ExampleScenario, "check_plan", check_plan)
    with pytest.raises(SystemExit, match="no node fits"):
        dispatch(monkeypatch, [{"id": "one", "model": "m"}])
    assert not (job / "output").exists()
    assert "`no node fits`" in report(job)[1]


def test_a_result_saved_for_another_plan_does_not_count(job, monkeypatch):
    dispatch(monkeypatch, [{"id": "one", "model": "new"}])
    Result(target=ExampleTarget(id="one", model="old"), outcome=Outcome.SUCCESS, reason="done").save()
    assert Result.load(ExampleTarget(id="one", model="new")) is None
    outputs(job)
    achieved, text = report(job)
    assert (achieved, "| one | missing | - | - |\n" in text) == (False, True)


@pytest.mark.parametrize(
    "targets, error",
    [
        ([], "at least 1 and at most 64"),
        ({"id": "one"}, "at least 1 and at most 64"),
        ([{"id": f"t{index}", "model": "m"} for index in range(65)], "at least 1 and at most 64"),
        (["one"], "invalid target"),
        ([{"id": "one"}], "model"),
        ([{"id": "one", "model": "m", "group": 0}], "group"),
        ([{"id": "../one", "model": "m"}], "slug"),
        ([{"id": "one", "model": "m"}] * 2, "unique"),
    ],
)
def test_an_invalid_plan_stops_before_any_resource(job, monkeypatch, targets, error):
    with pytest.raises(SystemExit, match=error):
        dispatch(monkeypatch, targets)
    assert not (job / "output").exists()
    achieved, text = report(job)
    assert not achieved and "No target was started in run 456, attempt 1: `" in text and error in text


def test_reporting_progress_outside_a_worker_job_does_nothing(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SHEPHERD_RESULTS", raising=False)
    ProgressReporter().stage("one", "benchmarking")
    ProgressReporter().save_checkpoint("one", {"round": 3})
    assert ProgressReporter().load_checkpoint("one") is None
    assert list(tmp_path.iterdir()) == []


def test_a_run_whose_planning_failed_reports_that_nothing_started(job):
    achieved, text = report(job)
    assert not achieved and "planning failed before the plan was saved" in text
