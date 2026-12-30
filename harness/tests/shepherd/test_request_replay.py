"""Issue #167 replayed from its label to the end, without a GPU, a model or GitHub.

What the workflows call is real: dispatch, plans, checkpoints, rounds, commits, reports and the dashboard. The test makes
Shepherd's decisions, and mocks/ has the other stand-ins.

Every state of the dashboard is saved as dashboard-<n>.md. To look at them: pytest --basetemp <directory>.
"""

import re

import pytest
from mocks.issue_167 import LAST_ROUND, ROUNDS
from mocks.replay import create_replay, end_to_end, interface, kernel
from mocks.workers import KERNEL, Campaign, RecordedWorkload, target_of


@pytest.fixture
def replay(monkeypatch, tmp_path):
    return create_replay(monkeypatch, tmp_path)


def play(replay, round):
    """The tasks of a round side by side, then its end-to-end step. Returns the step's result."""
    RecordedWorkload.round, Campaign.speedups = round, round.kernels
    waiting = [interface(round.interface), *map(kernel, round.kernels)]
    while waiting:
        started = replay.decide(*waiting)
        assert all(isinstance(id, int) for id in started) and replay.running() == started
        # They end in another order than they began, and one round of Shepherd answers all of them.
        ended = {id: replay.work(id) for id in reversed(started)}
        waiting = [
            task
            for id, task in zip(started, waiting)
            if not ended[id] or ended[id]["outcome"] == "interrupted"
        ]
    (step,) = replay.decide(end_to_end())
    return replay.work(step)


def decisions(result):
    """The last decision on each kernel, by its target."""
    paths = {re.sub(r".*/impls/|\.json$", "", item["path"]): item["path"] for item in result["candidates"]}
    return {
        target_of(paths[name]): trial
        for trial in result["trials"]
        for name in trial["tested"]
        if name in paths
    }


def test_the_request_of_issue_167_from_its_label_to_the_end(replay):
    replay.label()
    RecordedWorkload.round = ROUNDS[0]
    (baseline,) = replay.decide(end_to_end())
    assert "Measuring the baseline" in replay.draw()
    assert replay.work(baseline)["details"]["total_gain"] == 0

    for round in ROUNDS:
        details = play(replay, round)["details"]
        decided = decisions(details)
        assert decided.keys() == round.kernels.keys()
        assert {id for id, trial in decided.items() if trial["kept"]} == set(round.kept)
        reasons = {id: trial["reason"] for id, trial in decided.items()}
        assert {reasons[id] for id in round.not_served} <= {"AKLR did not serve it"}
        assert {reasons[id] for id in round.beaten} <= {"another kernel is as fast at every Point"}
        # The branch has what was kept so far, and the total is what #167 measured.
        assert details["total_gain"] == pytest.approx(round.total_gain, abs=2e-4)
        kept = {KERNEL.format(id) for earlier in ROUNDS[: details["round"] - 1] for id in earlier.kept}
        files = set(replay.request.files())
        assert {path for path in files if path.startswith("aklr/plugins/replay/impls")} == kept
        assert f"aklr/plugins/replay/{round.interface}/contract.py" in files
        body = replay.draw()
        assert f"## Throughput per GPU {details['total_gain']:+.1%}" in body
        assert f"[Round {details['round']}]" in body and "short of the goal of +10.0%" in body

    # Shepherd asks, and the answer starts its next round.
    replay.decide()
    question = "keep trying TLX for the prefill MLA?"
    replay.say(f"## Decision needed: {question}", "aklr-shepherd[bot]", "Bot")
    assert "Decision needed: keep trying TLX" in replay.draw()
    assert replay.ask("/shepherd no, work on the MoE decode")
    assert "Decision needed" not in replay.draw()

    assert play(replay, LAST_ROUND)["reason"] == "final acceptance: the goal is reached"
    (step,) = replay.decide(end_to_end(mode="acceptance"))
    accepted = replay.work(step)
    assert accepted["outcome"] == "success" and accepted["details"]["accuracy"] == "pass"
    replay.decide()
    replay.say("## Request finished: +11.1%, the goal was reached", "aklr-shepherd[bot]", "Bot")
    body = replay.draw()
    assert "goal of +10.0% reached" in body and "Request finished" in body and "Final acceptance" in body
    assert replay.running() == [] and not replay.wake()


def test_a_kernel_that_works_already_is_not_started_twice(replay):
    replay.label()
    started, refusal = replay.decide(kernel("moe-decode-288"), kernel("moe-decode-288"))
    assert refusal == f"run {started} is working on moe-decode-288"
    assert "not started" in replay.draw()
