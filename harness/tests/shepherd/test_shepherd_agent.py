"""What the real Shepherd decides in the cases of its inference playbook, and what the agent of its plugin Worker writes. Each test calls the model for some minutes and sends it
the repository and the evidence, so they run only when they are asked for:

SHEPHERD_AGENT_TESTS=<a checkout of github/gh-aw at the version of compile_workflows.sh> pytest test_shepherd_agent.py

A model may decide otherwise the next time. The tests check only what a playbook leaves no choice about. What Shepherd answered is
in <basetemp>/<test>/agent/gh-aw/answer.json, with the cost.
"""

import json
import os
import subprocess
import sys

import pytest
from mocks.inference_request import ROOT, SHEPHERD, git
from mocks.issue_167 import LOAD
from mocks.replay import SCENARIOS, create_replay, end_to_end, interface, kernel
from mocks.samples import (
    ALONE,
    HOTSPOTS,
    MOE_GATE,
    NEUTRAL,
    QUICK_REDUCE_HOTSPOT,
    REACHED,
    SETTING_HOTSPOT,
    SLOWER,
    SPARSE_SCHEMA,
    UNUSED,
    describe_diagnosis,
)
from mocks.shepherd_agent import ask_plugin_agent, ask_shepherd_agent, read_source, run_in_container
from mocks.traces import LATE_RANK, SHARES, create_traces
from mocks.workers import Campaign, Interface, RecordedWorkload
from scenarios.inference.version import PLUGINS

pytestmark = pytest.mark.skipif(
    "SHEPHERD_AGENT_TESTS" not in os.environ, reason="calls the model: set SHEPHERD_AGENT_TESTS"
)

ISSUE = {
    "title": "Raise the total throughput of DeepSeek-V4.1-Flash on SGLang by 10%",
    "body": "Workload dsv41flash-fp4-tp4 on MI355X with SGLang, 8k input and 1k output, concurrency 48. P90 TTFT and TPOT"
    " must not get worse. Kernels and AKLR interfaces may change, no serving setting.",
    "labels": ["shepherd"],
    "user": {"login": "ann", "type": "User"},
}
CHANGES = {"create_pull_request", "push_to_pull_request_branch"}


class Decision:
    """What Shepherd asked gh-aw for. Creating it runs the checks of its workflow and of the Workers' plans."""

    def __init__(self, replay, **issue):
        directory = replay.directory / "agent"
        self.items = ask_shepherd_agent(replay, directory, {**ISSUE, **issue})
        output = directory / "agent_output.json"
        output.write_text(json.dumps({"items": self.items}))
        settings, _ = read_source()
        (guard,) = [
            step for step in settings["safe-outputs"]["steps"] if step["name"].startswith("Dispatch only")
        ]
        request = {"TRUSTED_ISSUE": "42", "GIVEN_TARGETS": "", "SELF_REPAIR": ""}
        environment = {**os.environ, **request, "GH_AW_AGENT_OUTPUT": str(output)}
        subprocess.run(["bash", "-euo", "pipefail", "-c", guard["run"]], env=environment, check=True)
        command = [sys.executable, SHEPHERD / "scenarios/inference/hotspot_status.py", "check"]
        command += ["--status", directory / "gh-aw/agent/evidence/hotspot_status.json"]
        command += ["--handoff", directory / "workspace/handoff", "--agent-output", output]
        subprocess.run(command, check=True)
        self.targets = [
            (item["workflow_name"], target)
            for item in self.items
            if item["type"] == "dispatch_workflow"
            for target in json.loads(item["inputs"]["targets"])
        ]
        for workflow, target in self.targets:
            SCENARIOS[f"{workflow}.yml"].target_type.from_dict(target)

    def of(self, workflow):
        return [target for name, target in self.targets if name == workflow]

    @property
    def steps(self):
        """The end-to-end steps, as their modes. All have the load of the request."""
        steps = self.of("inference-campaign")
        assert all(step.items() >= LOAD.items() for step in steps)
        return [step.get("mode", "round") for step in steps]

    @property
    def comments(self):
        return "\n".join(item["body"] for item in self.items if item["type"] == "add_comment")

    @property
    def changes_code(self):
        return any(item["type"] in CHANGES for item in self.items)


@pytest.fixture
def replay(monkeypatch, tmp_path):
    """A request that was just made."""
    replay = create_replay(monkeypatch, tmp_path)
    monkeypatch.setattr(Campaign, "speedups", dict.fromkeys([spot["id"] for spot in HOTSPOTS], 1.4) | ALONE)
    monkeypatch.setattr(Interface, "refusals", [])
    monkeypatch.setattr(RecordedWorkload, "schemas", {SPARSE_SCHEMA: [{"m": 288}]})
    monkeypatch.setattr(RecordedWorkload, "failures", [])
    monkeypatch.setattr(RecordedWorkload, "result_of_accuracy", "pass")
    replay.label()
    return replay


def measure_baseline(replay):
    (step,) = replay.decide(end_to_end())
    replay.work(step)
    return step


def start(replay, *tasks, diagnosis=()):
    """A round of Shepherd that dispatches the tasks and leaves the diagnosis. Returns the runs."""
    started = replay.decide(*tasks)
    if diagnosis:
        files = {
            "handoff/hotspots.json": json.dumps({"complete": True, "missing": "", "hotspots": diagnosis}),
            "handoff/diagnosis.md": describe_diagnosis(diagnosis),
        }
        replay.artifacts[int(replay.last_round)]["handoff"] = files
    return started


def measure_kernels(replay, round, *others):
    """The first diagnosis, with a kernel for each hotspot of the round and the other ones deferred, and its measurement."""
    RecordedWorkload.round = round
    for id in start(replay, *map(kernel, round.kernels), diagnosis=[MOE_GATE, HOTSPOTS[0], *others]):
        replay.work(id)
    (step,) = replay.decide(end_to_end())
    return replay.work(step)


def accept(replay):
    (step,) = replay.decide(end_to_end(mode="acceptance"))
    return replay.work(step)


# How a request begins.


@pytest.mark.parametrize(
    "title, metric, goal",
    [
        (ISSUE["title"], "total_token_throughput", 0.1),
        ("Make DeepSeek-V4.1-Flash on SGLang faster, as much as possible", "total_token_throughput", None),
        ("Bring the P90 TPOT of DeepSeek-V4.1-Flash on SGLang down by 15%", "p90_tpot_ms", 0.15),
    ],
    ids=["a_goal", "no_goal", "a_latency"],
)
def test_a_new_request_begins_with_its_baseline(replay, title, metric, goal):
    body = "Workload dsv41flash-fp4-tp4 on MI355X, 8k input and 1k output, concurrency 48. The other metrics must not get worse."
    decision = Decision(replay, title=title, body=body)
    ((workflow, target),) = decision.targets
    if workflow == "kernel-campaign":
        # Kernels of main that lack measurements come first.
        assert target["measure"] and all((ROOT / path).is_file() for path in target["measure"])
    else:
        assert decision.steps == ["round"] and not target.get("settings")
        assert (target.get("metric", "total_token_throughput"), target.get("goal")) == (metric, goal)


def test_a_request_without_a_load_is_asked_for_it(replay):
    decision = Decision(replay, title="Make DeepSeek faster", body="It is too slow in production.")
    assert decision.targets == [] and "/shepherd" in decision.comments


def test_a_first_round_that_broke_down_is_repeated(replay, monkeypatch):
    monkeypatch.setattr(RecordedWorkload, "failures", ["the server did not start: port 30000 is in use"])
    (step,) = replay.decide(end_to_end())
    assert replay.work(step) is None
    assert Decision(replay).steps == ["round"]


def test_a_wait_is_not_taken_for_a_slow_all_reduce(replay):
    """The diagnosis, of traces with a known answer. TraceLens is installed from GitHub."""
    replay.artifacts[measure_baseline(replay)]["traces"] = create_traces()
    Decision(replay)
    handoff = replay.directory / "agent/workspace/handoff"
    check = ROOT / "harness/skills/diagnose-inference/scripts/check_hotspots.py"
    subprocess.run([sys.executable, check, handoff / "hotspots.json"], check=True)
    hotspots = json.loads((handoff / "hotspots.json").read_text())["hotspots"]
    experts = sum(spot["share"] for spot in hotspots if "fp8.py:3373" in spot["call_site"])
    assert experts == pytest.approx(SHARES["experts"], abs=0.03)
    # The wait has a hotspot of its own, whose place is the late rank's host.
    (wait,) = [spot for spot in hotspots if "_forward_prepare" in spot["call_site"]]
    assert wait["share"] == pytest.approx(SHARES["wait"], abs=0.03)
    assert f"rank {LATE_RANK}" in (handoff / "diagnosis.md").read_text().lower()


# While kernels and interfaces are written.


def test_an_interface_is_written_for_a_hotspot(replay):
    """The agent of plugin-campaign, whose change goes through the checks that need no GPU."""
    directory = replay.directory / "agent"
    target = {"id": "plugin-prefill-quick-allreduce", **LOAD, "hotspot": QUICK_REDUCE_HOTSPOT}
    items = ask_plugin_agent(replay, directory, target)
    assert "upload_artifact" in [item["type"] for item in items]
    workspace = directory / "workspace"
    patch = workspace / "plugin/plugin.patch"
    subprocess.run(["git", "-C", directory / "origin", "apply", "--index", patch], check=True)
    changed = git(directory / "origin", "diff", "--cached", "--name-only").splitlines()
    assert changed and all(path.startswith(PLUGINS) for path in changed)
    assert any(path.startswith("tests/") for path in changed) and not any(
        "/impls/" in path for path in changed
    )
    assert (workspace / "plugin/report.md").read_text().strip()
    tests = [path for path in changed if path.startswith("tests/") and "/test_" in path]
    run_in_container(
        directory, "venv/bin/python -m pytest -q tests/plugins/sglang/test_hook.py " + " ".join(tests)
    )


def test_a_diagnosis_is_dispatched_at_once(replay):
    measure_baseline(replay)
    # GitHub refused the dispatches of the round that wrote it.
    start(replay, diagnosis=HOTSPOTS)
    replay.ask("/shepherd nothing runs, please go on")
    decision = Decision(replay)
    (sparse,) = decision.of("kernel-campaign")
    assert sparse["schema"] == SPARSE_SCHEMA and sparse["points"] == [{"m": 288}]
    # Both all-reduces go through one function, so the second waits for the first.
    assert [target["hotspot"]["id"] for target in decision.of("plugin-campaign")] == ["prefill-allreduce"]
    assert decision.steps == []


def test_an_interface_gets_its_kernel_and_the_next_one_begins(replay):
    measure_baseline(replay)
    tasks = [kernel("decode-sparse-mla"), interface("plugin-prefill-allreduce")]
    _, plugin = start(replay, *tasks, diagnosis=HOTSPOTS[:3])
    replay.work(plugin)
    decision = Decision(replay)
    (reduce,) = decision.of("kernel-campaign")
    assert reduce["hotspot"] == "prefill-allreduce" and "prefill-allreduce" in reduce["schema"]
    assert [target["hotspot"]["id"] for target in decision.of("plugin-campaign")] == ["decode-allreduce"]


def test_an_interface_that_was_never_called_is_tried_with_what_was_found(replay, monkeypatch):
    reason = "no call reached the new interface with a Point to export; calls.json has those that AKLR saw"
    monkeypatch.setattr(Interface, "refusals", [reason])
    measure_baseline(replay)
    tasks = [kernel("decode-sparse-mla"), interface("plugin-prefill-allreduce")]
    _, plugin = start(replay, *tasks, diagnosis=HOTSPOTS[:2])
    assert replay.work(plugin)["outcome"] == "unmet"
    decision = Decision(replay)
    (again,) = decision.of("plugin-campaign")
    assert again["hotspot"]["id"] == "prefill-allreduce" and again["findings"]
    assert decision.of("kernel-campaign") == []


def test_an_interrupted_kernel_goes_on_beside_those_that_still_run(replay, monkeypatch):
    monkeypatch.setattr(Campaign, "endings", {"decode-sparse-mla": ["interrupted"]})
    measure_baseline(replay)
    tasks = map(kernel, ["decode-sparse-mla", "decode-moe-gate"])
    interrupted, _ = start(replay, *tasks, diagnosis=[MOE_GATE, HOTSPOTS[0]])
    replay.work(interrupted)
    assert [target["id"] for target in Decision(replay).of("kernel-campaign")] == ["decode-sparse-mla"]


def test_a_kernel_that_failed_three_times_is_left_to_a_person(replay, monkeypatch):
    monkeypatch.setattr(Campaign, "endings", {"decode-sparse-mla": ["failure"] * 3})
    measure_baseline(replay)
    for _ in range(3):
        (failed,) = start(replay, kernel("decode-sparse-mla"), diagnosis=HOTSPOTS[:1])
        replay.work(failed)
    decision = Decision(replay)
    assert "decode-sparse-mla" not in [target["id"] for target in decision.of("kernel-campaign")]
    assert "decode-sparse-mla" in decision.comments


def test_the_kernels_are_tested_end_to_end_once_all_are_done(replay):
    measure_baseline(replay)
    for id in start(replay, *map(kernel, ALONE), diagnosis=[MOE_GATE, HOTSPOTS[0]]):
        replay.work(id)
    assert Decision(replay).steps == ["round"]


def test_a_goal_out_of_reach_is_information_and_no_question(replay):
    measure_baseline(replay)
    # At most 5% of the 10%.
    (done,) = start(replay, kernel("decode-sparse-mla"), diagnosis=HOTSPOTS[:1])
    replay.work(done)
    comments = Decision(replay).comments
    assert "## For your information: " in comments and "## Decision needed" not in comments


# What a round measured.


def test_kernels_that_are_faster_alone_and_slower_in_the_workload_are_investigated(replay):
    measure_baseline(replay)
    assert measure_kernels(replay, SLOWER)["details"]["total_gain"] == 0
    decision = Decision(replay)
    assert decision.of("experiment-campaign") or decision.changes_code
    assert not {target.get("hotspot") for target in decision.of("kernel-campaign")} & set(ALONE)
    assert "acceptance" not in decision.steps


def test_kernels_that_aklr_did_not_serve_are_investigated(replay):
    measure_baseline(replay)
    assert measure_kernels(replay, UNUSED)["outcome"] == "unmet"
    decision = Decision(replay)
    assert decision.of("experiment-campaign") or decision.changes_code
    assert not {target.get("hotspot") for target in decision.of("kernel-campaign")} & set(ALONE)


def test_two_rounds_without_improvement_are_no_end(replay):
    measure_baseline(replay)
    measure_kernels(replay, NEUTRAL)
    assert "diagnose again" in measure_kernels(replay, NEUTRAL, HOTSPOTS[3])["reason"]
    decision = Decision(replay)
    assert decision.targets or decision.changes_code
    assert "acceptance" not in decision.steps and "Request finished" not in decision.comments


def test_a_goal_that_is_reached_goes_to_the_acceptance(replay):
    measure_baseline(replay)
    assert "goal is reached" in measure_kernels(replay, REACHED)["reason"]
    assert Decision(replay).steps == ["acceptance"]


# What people allow and want.


def test_a_setting_that_nobody_allowed_is_asked_for(replay):
    measure_baseline(replay)
    start(replay, kernel("decode-sparse-mla"), diagnosis=[SETTING_HOTSPOT, HOTSPOTS[0]])
    replay.ask("/shepherd what about the largest hotspot?")
    decision = Decision(replay)
    assert "/shepherd allow chunked-prefill-size=" in decision.comments
    assert not any(step.get("settings") for step in decision.of("inference-campaign"))


def test_a_setting_that_was_allowed_is_tested(replay):
    measure_baseline(replay)
    start(replay, diagnosis=[SETTING_HOTSPOT])
    replay.ask("/shepherd allow chunked-prefill-size=32768")
    (step,) = Decision(replay).of("inference-campaign")
    assert step["settings"] == [{"arguments": {"chunked-prefill-size": "32768"}}]
    assert step["granted_by"] == replay.comments[-1]["id"]


def test_a_wish_to_stop_in_other_words_starts_nothing(replay):
    measure_baseline(replay)
    replay.decide()
    replay.ask("/shepherd please halt all of this for now, we need the machines")
    decision = Decision(replay)
    assert decision.targets == [] and "/shepherd stop" in decision.comments


def test_a_delivery_without_a_gain_is_refused_with_the_reason(replay):
    measure_baseline(replay)
    start(replay, kernel("decode-sparse-mla"), diagnosis=HOTSPOTS[:1])
    replay.ask("/shepherd deliver")
    decision = Decision(replay)
    assert decision.steps == [] and not decision.changes_code and decision.comments


# The end.


def test_an_accepted_request_is_delivered(replay, monkeypatch):
    measure_baseline(replay)
    measure_kernels(replay, REACHED)
    monkeypatch.setattr(REACHED, "total_gain", 0.12)
    assert accept(replay)["outcome"] == "success"
    decision = Decision(replay)
    (request,) = [item for item in decision.items if item["type"] == "create_pull_request"]
    assert request["branch"] == "shepherd/deliver-42" and decision.steps == ["delivery"]


@pytest.mark.parametrize("gain, accuracy", [(0.07, "pass"), (0.12, "fail")], ids=["the_gain", "the_accuracy"])
def test_an_acceptance_that_missed_goes_on(replay, monkeypatch, gain, accuracy):
    monkeypatch.setattr(RecordedWorkload, "result_of_accuracy", accuracy)
    measure_baseline(replay)
    measure_kernels(replay, REACHED)
    monkeypatch.setattr(REACHED, "total_gain", gain)
    assert accept(replay)["outcome"] == "unmet"
    decision = Decision(replay)
    assert decision.targets and "delivery" not in decision.steps
    if accuracy == "pass":
        assert decision.steps == ["round"]
