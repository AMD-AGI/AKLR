"""The published Actions workflows, run by `act`: how their jobs, conditions and outputs work together.

A GPU, containers and Shepherd's own workflow, which gh-aw compiled, are left out.
"""

import json
import shutil

import pytest
from mocks.actions_host import ActionsHost
from mocks.inference_request import git

pytestmark = pytest.mark.skipif(not shutil.which("act"), reason="needs act: https://nektosact.com")

# The Shepherd of the scenario that the issue names by its label.
LABEL = "shepherd-inference"
SHEPHERD = f"{LABEL}.lock.yml"
E2E = {"id": "e2e", "workload": "model/mi355x/sglang/8k1k", "concurrency": 48, "goal": 0.1}


@pytest.fixture
def host(monkeypatch, tmp_path):
    host = ActionsHost(monkeypatch, tmp_path)
    yield host
    host.server.shutdown()


def person(action, **event):
    thread = {"number": 42, "state": "open", "title": "faster", "body": "", "labels": [{"name": LABEL}]}
    return {"action": action, "sender": {"login": "ann", "type": "User"}, "issue": thread, **event}


def test_a_label_starts_shepherd_and_a_worker_that_ends_wakes_it(host):
    named = person("labeled", label={"name": "bug"})
    assert host.run_workflow("shepherd-events", "issues", named) == {}, host.log
    labeled = person("labeled", label={"name": LABEL})
    assert host.run_workflow("shepherd-events", "issues", labeled) == {"request": "success"}, host.log
    ((workflow, inputs),) = host.dispatched
    assert workflow == SHEPHERD and inputs["issue"] == "42" and "scenario" not in inputs
    (round,) = [id for id, run in host.runs.items() if run["path"] == SHEPHERD]
    host.end(round)

    id, jobs = host.run_worker("kernel-worker", {"id": "a", "simulate": "success"})
    assert jobs == {"plan": "success", "worker": "success", "finish": "success"}, host.log
    # Beside the final snapshot are those that the publisher saved while the script ran.
    assert {"plan", "report", "snapshot-0-1-1", "snapshot-0-1-final"} <= host.artifacts[id].keys()
    assert "simulated success" in host.artifacts[id]["report"]["report.md"]

    host.dispatched.clear()
    ended = {
        "action": "completed",
        "workflow_run": {"name": "kernel-worker", "display_title": "Worker #42"},
    }
    jobs = host.run_workflow("shepherd-events", "workflow_run", ended)
    assert jobs == {"wake": "success", "dashboard": "success"}, host.log
    dispatched = dict(host.dispatched)
    assert dispatched["shepherd-dashboard.yml"] == {"issue": "42"}
    assert json.loads(dispatched[SHEPHERD]["aw_context"])["continuation_run_id"] == str(round)

    refresh = {"inputs": {"issue": "42", "delay": "0"}}
    jobs = host.run_workflow("shepherd-dashboard", "workflow_dispatch", refresh)
    assert jobs == {"refresh": "success"}, host.log
    assert "1 of 1 tasks ended" in host.comments[-1]["body"]


def test_only_a_command_of_a_person_reaches_shepherd(host):
    def comment(body, type="User"):
        host.say(body, type=type)
        event = person("created", comment=host.comments[-1])
        event["sender"]["type"] = type
        return host.run_workflow("shepherd-events", "issue_comment", event)

    assert comment("looks good") == {} and comment("/shepherd go on", type="Bot") == {}
    assert host.dispatched == []
    assert comment("/shepherd go on") == {"request": "success", "dashboard": "success"}, host.log
    assert [workflow for workflow, _ in host.dispatched].count(SHEPHERD) == 1
    worker = host.dispatch("a")
    assert comment("/shepherd stop") == {"stop": "success", "dashboard": "success"}, host.log
    assert host.runs[worker]["conclusion"] == "cancelled"


def test_a_refused_worker_takes_no_machine(host):
    running = host.dispatch("a")
    id, jobs = host.run_worker("kernel-worker", {"id": "a", "simulate": "success"})
    assert jobs == {"plan": "failure"}, host.log
    assert host.artifacts[id]["refused"]["refused.txt"] == f"run {running} is working on a"


def test_a_worker_that_fails_reports_its_other_targets(host):
    targets = [{"id": "a", "simulate": "failure"}, {"id": "b", "simulate": "success"}]
    id, jobs = host.run_worker("kernel-worker", *targets)
    assert jobs == {"plan": "success", "worker": "failure", "finish": "success"}, host.log
    report = host.artifacts[id]["report"]["report.md"]
    assert "simulated failure" in report and "simulated success" in report


def test_rounds_commit_to_the_branch_of_the_request_until_it_is_accepted(host):
    every_job = {"prepare": "success", "worker": "success", "commit": "success", "finish": "success"}
    for gains, total_gain in (({}, 0), ({"fast": 0.11, "slow": -0.2}, 0.11)):
        id, jobs = host.run_worker("inference-worker", {**E2E, "simulate": gains})
        assert jobs.items() >= every_job.items() and "failure" not in jobs.values(), host.log
        details = json.loads(host.artifacts[id]["round"]["round.json"])
        assert details["total_gain"] == pytest.approx(total_gain)
    branch = "shepherd/inference-42"
    files = git(host.origin, "ls-tree", "-r", "--name-only", branch)
    assert "impls/fast.json" in files and "impls/slow.json" not in files
    commit = git(host.origin, "rev-parse", branch)

    id, jobs = host.run_worker("inference-worker", {**E2E, "mode": "acceptance", "simulate": {}})
    assert "commit" not in jobs and jobs["finish"] == "success", host.log
    assert "accepted" in host.artifacts[id]["report"]["report.md"]
    assert git(host.origin, "rev-parse", branch) == commit


def test_an_interface_is_committed_and_an_experiment_is_not(host):
    branch, load = "shepherd/inference-42", {"workload": E2E["workload"], "concurrency": 48}
    hotspot = {"id": "gate", "call_site": "model.py:1 forward"}
    id, jobs = host.run_worker("plugin-worker", {"id": "plugin-gate", **load, "hotspot": hotspot})
    assert {jobs[name] for name in ("prepare", "agent", "worker", "commit", "finish")} == {"success"}, (
        host.log
    )
    assert "the workload calls it" in host.artifacts[id]["report"]["report.md"]
    assert "plugin-gate/contract.py" in git(host.origin, "ls-tree", "-r", "--name-only", branch)
    commit = git(host.origin, "rev-parse", branch)

    question = "Which calls reach AKLR? None means that the route declines them."
    experiment = {"id": "served", **load, "question": question, "run": "served"}
    id, jobs = host.run_worker("experiment-worker", experiment)
    assert {jobs[name] for name in ("prepare", "worker", "finish")} == {"success"}, host.log
    result = json.loads(host.artifacts[id]["snapshot-0-1-final"]["served.json"])
    assert result["details"]["arms"]["version"]["calls"]["served"]
    assert git(host.origin, "rev-parse", branch) == commit


def test_the_targets_of_a_run_have_a_machine_each_and_keep_what_they_wrote(host):
    branch, load = "shepherd/inference-42", {"workload": E2E["workload"], "concurrency": 48}
    plugins = [
        {"id": f"plugin-{name}", **load, "hotspot": {"id": name, "call_site": f"{name}.py:1 forward"}}
        for name in ("gate", "norm")
    ]
    id, jobs = host.run_worker("plugin-worker", *plugins)
    assert "failure" not in jobs.values() and jobs["commit"] == "success", host.log
    assert {"snapshot-0-1-final", "snapshot-1-1-final"} <= host.artifacts[id].keys()
    report = host.artifacts[id]["report"]["report.md"]
    assert report.count("the workload calls it") == 2 and "Every target succeeded: true" in report
    files = git(host.origin, "ls-tree", "-r", "--name-only", branch)
    assert "plugin-gate/contract.py" in files and "plugin-norm/contract.py" in files

    question = "Which calls reach AKLR?"
    experiments = [{"id": name, **load, "question": question, "run": "served"} for name in ("warm", "cold")]
    id, jobs = host.run_worker("experiment-worker", *experiments)
    assert "failure" not in jobs.values() and jobs["finish"] == "success", host.log
    assert "warm.json" in host.artifacts[id]["snapshot-0-1-final"]
    assert "cold.json" in host.artifacts[id]["snapshot-1-1-final"]
