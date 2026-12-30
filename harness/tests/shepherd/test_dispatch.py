"""Workers as background tasks of Shepherd, on a GitHub kept in memory: they run at once, end in any order, fail and are
stopped, and Shepherd starts a round whenever there is something it has not seen."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd"))

from common.request import dispatch
from common.request.dispatch import Request, ask_shepherd
from common.request.evidence import save_evidence
from common.request.worker_run import read_target_ids
from mocks.github import SHEPHERD, TRIAGE, GitHub


@pytest.fixture
def github(monkeypatch, tmp_path):
    github = GitHub(monkeypatch, tmp_path)
    github.round()
    return github


def test_one_worker_that_ends_starts_a_round_while_the_others_go_on(github):
    a, b, c = (github.dispatch(target) for target in "abc")
    assert not github.wake()
    github.end(b)
    assert github.wake()
    github.begin_round()
    # The round dispatches what follows b beside those that still run.
    d = github.dispatch("d")
    assert github.running() == [a, c, d]
    assert not github.wake()


def test_ends_that_come_close_together_are_answered_by_one_round(github):
    a, b, c = (github.dispatch(target) for target in "abc")
    github.end(a)
    assert github.wake()
    github.end(b)
    assert not github.wake()
    github.begin_round()
    assert not github.wake()
    github.end(c)
    assert github.wake()


def test_what_ended_while_a_round_decided_starts_another_one(github):
    a, b = github.dispatch("a"), github.dispatch("b")
    github.end(a)
    deciding = github._add_run("Shepherd #42", SHEPHERD)
    github.end(b)
    # Its session is not saved yet, so the next round could not continue it.
    assert not github.wake()
    github.end(deciding)
    assert github.wake() and github.continued() == str(deciding)


def test_a_round_that_has_no_job_yet_will_see_everything(github):
    a = github.dispatch("a")
    github.runs[github._add_run("Shepherd #42", SHEPHERD)]["has_no_job"] = True
    github.end(a)
    assert not github.wake()


def test_a_target_is_worked_on_by_one_run_at_a_time(github):
    a = github.dispatch("a", "b")
    assert github.dispatch("b", "c") == f"run {a} is working on b"
    assert github.dispatch("b", by_person=True) == f"run {a} is working on b"
    assert isinstance(github.dispatch("c"), int)
    github.end(a)
    assert isinstance(github.dispatch("b"), int)


def test_after_three_failures_in_a_row_only_a_person_goes_on_with_the_target(github, tmp_path):
    for conclusion in ("failure", "success", "failure", "failure"):
        github.end(github.dispatch("a"), conclusion)
    github.end(github.dispatch("a", "b"), "failure")
    assert github.dispatch("a") == "a failed 3 times in a row"
    assert isinstance(github.dispatch("b"), int)
    # Shepherd learns it before it dispatches.
    save_evidence(Request(github, 42), tmp_path / "evidence")
    assert (
        "Only a person may start it again: a failed 3 times in a row."
        in (tmp_path / "evidence/runs.md").read_text()
    )
    for body, author in [("/shepherd go on", "eve"), ("/shepherd go on", "stranger"), ("go on", "ann")]:
        github.say(body, author)
        assert github.dispatch("a") == "a failed 3 times in a row"
    github.say("/shepherd go on")
    assert isinstance(github.dispatch("a"), int)


def test_a_person_may_start_what_shepherd_may_not(github):
    for _ in range(3):
        github.end(github.dispatch("a"), "failure")
    assert isinstance(github.dispatch("a", by_person=True), int)


def test_a_run_that_failed_before_it_had_a_plan_counts_for_every_target(github):
    for _ in range(3):
        github.end(github._add_run("Example #42", "kernel-worker.yml"), "failure")
    assert github.wake()
    assert "failed 3 times" in github.dispatch("a")


def test_a_run_that_was_cancelled_on_github_is_left_to_a_person(github):
    github.end(github.dispatch("a"), "cancelled")
    assert github.wake()
    assert "cancelled on GitHub or by a time limit" in github.dispatch("a")
    assert isinstance(github.dispatch("b"), int)


def test_a_stop_ends_every_worker_and_the_next_request_goes_on(github):
    a = github.dispatch("a")
    github.dispatch("b")
    github.end(a)
    github.say("/shepherd stop")
    assert github.running() == [] and github.comments[-1]["applied"]
    assert not github.wake()
    assert "a person stopped the request" in github.dispatch("b")
    assert "a person stopped the request" in github.dispatch("b", by_person=True)
    github.say("/shepherd", "eve")
    assert "a person stopped the request" in github.dispatch("b")
    github.say("/shepherd go on")
    assert isinstance(github.dispatch("b"), int)


def test_a_worker_that_ends_after_the_next_request_was_still_stopped(github):
    b = github.dispatch("b")
    github.stubborn_runs = {b}
    github.say("/shepherd stop")
    github.say("/shepherd go on")
    github.end(b, "cancelled")
    assert isinstance(github.dispatch("b"), int)


def test_one_worker_that_cannot_be_cancelled_does_not_keep_the_others_running(github):
    a, _ = github.dispatch("a"), github.dispatch("b")
    github.stubborn_runs = {a}
    github.say("/shepherd stop")
    assert github.running() == [a]
    assert (
        f"@ann Nothing new starts, but GitHub did not cancel run {a}: HTTP 409" in github.comments[-1]["body"]
    )
    # Its answer names the command, but no person wrote it.
    assert "a person stopped" in github.dispatch("c")


def test_a_stop_with_other_words_stops_the_request(github):
    github.dispatch("a")
    github.say("/shepherd stop, the numbers are wrong")
    assert github.running() == []
    assert "a person stopped the request" in github.dispatch("b")


def test_a_stop_by_someone_without_write_permission_does_nothing(github):
    a = github.dispatch("a")
    with pytest.raises(SystemExit, match="no write permission"):
        github.say("/shepherd stop", "eve")
    assert github.running() == [a] and isinstance(github.dispatch("b"), int)


def test_closing_the_issue_ends_every_worker(github, monkeypatch, tmp_path):
    github.dispatch("a")
    github.dispatch("b")
    github.state = "closed"
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"action": "closed", "issue": {"number": 42}}))
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    monkeypatch.setattr(sys, "argv", ["dispatch", "stop"])
    monkeypatch.setattr(dispatch, "Repository", lambda name: github)
    with pytest.raises(SystemExit) as exit:
        dispatch.main()
    assert exit.value.code is None and github.running() == []


def test_a_closed_issue_starts_nothing(github):
    github.end(github.dispatch("a"))
    github.state = "closed"
    assert not github.wake()
    assert github.dispatch("b") == "#42 is closed"


def test_a_refused_run_is_no_news(github):
    a = github.dispatch("a")
    assert isinstance(github.dispatch("a"), str)
    assert not github.wake()
    github.end(a)
    assert github.wake()


def test_a_round_that_failed_is_repeated_three_times_at_most(github):
    github.end(github.dispatch("a"))
    for _ in range(3):
        assert github.wake()
        (id,) = [id for id, run in github.runs.items() if run["status"] == "queued"]
        github.end(id, "failure")
    assert not github.wake()


def test_runs_that_belong_to_no_request_of_shepherd_start_no_round(github):
    github.end(github.dispatch("a", issue="", by_person=True))
    github.end(github._add_run("Example #43", "kernel-worker.yml"))
    assert not github.wake()


def test_what_ended_long_ago_starts_no_round(github):
    a = github.dispatch("a")
    github.end(a)
    github.runs[a]["updated_at"] = "2026-01-01T00:00:00Z"
    assert not github.wake()


def test_shepherd_reads_how_every_run_stands_and_what_it_left(github, tmp_path):
    a, b = github.dispatch("a"), github.dispatch("b")
    refusal = github.dispatch("a")
    github.artifacts[a]["snapshot-0-1-final"] = {"a.json": '{"outcome": "success"}'}
    github.artifacts[a]["report"] = {"report.md": "report of a"}
    log = json.dumps({"target": "b", "stage": "tuning"})
    github.artifacts[b]["snapshot-0-1-1"] = {"progress.jsonl": log}
    github.end(a)
    evidence = tmp_path / "evidence"
    save_evidence(Request(github, 42), evidence)
    runs = (evidence / "runs.md").read_text()
    assert runs.count("**[Run") == 3 and "| `b` | `tuning` |" in runs and f"refused: `{refusal}`" in runs
    assert (evidence / str(a) / "results/a.json").read_text() == '{"outcome": "success"}'
    assert (evidence / str(a) / "report.md").read_text() == "report of a"
    assert (evidence / str(b) / "plan.json").is_file()


def test_a_round_continues_the_session_of_its_own_issue(github):
    (first,) = github.runs
    github.round(issue=43)
    github.end(github.dispatch("a"))
    assert github.wake() and github.continued() == str(first)


def test_the_first_round_of_an_issue_names_no_session_but_gives_the_context_that_makes_it_new(github):
    github.runs.clear()
    github.round(issue=43)
    assert github.ask("/shepherd make it faster")
    assert github.continued() is None and json.loads(github.inputs["aw_context"])["actor"] == "ann"


def test_the_label_starts_a_round_and_leaves_the_scenario_to_shepherd(github):
    event = {"issue": {"number": 42}, "label": {"name": "shepherd"}, "sender": {"login": "ann"}}
    ask_shepherd(github, event)
    assert github.inputs.keys() == {"issue", "aw_context"}
    assert json.loads(github.inputs["aw_context"])["trigger_label"] == "shepherd"


def test_a_comment_while_a_round_runs_is_answered_by_the_next_one(github):
    working = github._add_run("Shepherd #42", SHEPHERD)
    assert not github.ask()
    assert not github.wake()
    github.end(working)
    assert github.wake() and github.continued() == str(working)
    # gh-aw checks the permission of the person and the origin of a pull request as for a round started at once.
    context = json.loads(github.inputs["aw_context"])
    assert context["actor"] == "ann" and context["item_number"] == "42"
    github.begin_round()
    assert not github.wake()


def test_an_expired_session_is_not_continued(github):
    (first,) = github.runs
    github.artifacts[first].clear()
    assert github.ask() and github.continued() is None


REPAIR = "shepherd/fix-42"


def test_every_version_of_a_repair_starts_the_count_of_failures_anew(github):
    for _ in range(3):
        github.end(github.dispatch("a"), "failure")
    assert github.dispatch("a") == "a failed 3 times in a row"
    for _ in range(3):
        github.end(github.dispatch("a", branch=REPAIR, commit="1"), "failure")
    assert github.dispatch("a", branch=REPAIR, commit="1") == "a failed 3 times in a row"
    assert isinstance(github.dispatch("a", branch=REPAIR, commit="2"), int)


def test_a_worker_with_a_repair_wakes_shepherd_and_is_shown_as_one(github, tmp_path):
    a = github.dispatch("a", branch=REPAIR, commit="1234567890")
    assert "is working on a" in github.dispatch("a")
    github.end(a)
    assert github.wake()
    save_evidence(Request(github, 42), tmp_path / "evidence")
    assert "with the repair 123456789 of the automation" in (tmp_path / "evidence/runs.md").read_text()


def test_a_worker_of_another_branch_belongs_to_no_request(github):
    github.end(github.dispatch("a", branch="feature"))
    assert not github.wake()


def save_traces(github, directory, *runs):
    """Which of the runs, given as workflow and size of their traces, have them in the evidence, and runs.md."""
    ids = []
    for workflow, size in runs:
        id = github._add_run("Example #42", workflow)
        github.artifacts[id]["traces"] = {"rank0.json": "x"}
        github.sizes[id] = size
        ids.append(id)
    save_evidence(Request(github, 42), directory)
    return [(directory / f"{id}/traces").is_dir() for id in ids], (directory / "runs.md").read_text()


def test_shepherd_gets_the_newest_traces_of_every_worker(github, tmp_path):
    rounds, experiment = ("inference-worker.yml", 1), ("experiment-worker.yml", 1)
    saved, runs = save_traces(github, tmp_path, rounds, rounds, experiment)
    assert saved == [False, True, True] and "traces" not in runs


def test_the_traces_of_each_target_of_a_run_are_kept_apart(github, tmp_path):
    id = github._add_run("Example #42", "experiment-worker.yml")
    github.artifacts[id] |= {
        "traces-warm": {"manifest.json": "warm"},
        "traces-cold": {"manifest.json": "cold"},
    }
    save_evidence(Request(github, 42), tmp_path)
    assert (tmp_path / f"{id}/traces/warm/manifest.json").read_text() == "warm"
    assert (tmp_path / f"{id}/traces/cold/manifest.json").read_text() == "cold"


def test_older_traces_do_not_stand_for_the_newest_that_are_too_large(github, tmp_path):
    workflow = "inference-worker.yml"
    saved, runs = save_traces(github, tmp_path, (workflow, 1), (workflow, 5 * 2**30))
    assert saved == [False, False]
    assert "The traces of run 12 were not fetched: they have 5.0 GB." in runs


def test_shepherd_gets_what_every_round_of_its_own_issue_left(github, tmp_path):
    first, other, second = github.round(), github.round(issue=43), github.round()
    for run_id in (first, other, second):
        github.artifacts[run_id]["handoff"] = {"handoff/hotspots.json": str(run_id)}
    save_evidence(Request(github, 42), tmp_path / "evidence")
    left = {file.read_text() for file in (tmp_path / "evidence").glob("*/handoff/hotspots.json")}
    assert left == {str(first), str(second)}


@pytest.mark.parametrize("targets", ["", "not json", "{}", '["a"]', '[{"id": ["a"]}]', "3"])
def test_targets_that_the_plan_will_refuse_name_nothing(targets):
    assert read_target_ids(targets) == set()


def test_a_request_that_names_no_scenario_goes_to_the_triage_whose_label_starts_the_scenarios_shepherd(
    github,
):
    github.labels = []
    assert github.ask("/shepherd make it faster")
    (triage,) = github.running()
    assert github.runs[triage]["path"] == TRIAGE
    # The triage sets the label as the App, while its own run still goes on.
    assert github.label("shepherd-kernel", "aklr-shepherd[bot]", "Bot") == ["kernel-orchestrator.lock.yml"]
    # The round answers the person who asked, whose permission gh-aw checks.
    assert json.loads(github.inputs["aw_context"])["actor"] == "ann"
    github.end(triage)
    assert not github.wake()


def test_a_label_of_a_scenario_starts_its_shepherd_without_the_triage(github):
    github.labels = []
    assert github.label("shepherd-kernel") == ["kernel-orchestrator.lock.yml"]
    assert json.loads(github.inputs["aw_context"])["trigger_label"] == "shepherd-kernel"


def test_the_label_of_the_triage_starts_it(github):
    github.labels = []
    assert github.label("shepherd") == [TRIAGE]


def test_the_labels_of_two_scenarios_go_to_the_triage(github):
    assert github.label("shepherd-kernel") == [TRIAGE]


def test_a_label_of_no_scenario_starts_nothing(github):
    assert github.label("shepherd-nothing") == []


def test_a_label_of_another_bot_starts_nothing(github):
    github.labels = []
    assert github.label("shepherd-kernel", "other[bot]", "Bot") == []


def test_news_goes_to_the_shepherd_of_the_label_that_the_issue_has_now(github):
    a = github.dispatch("a")
    github.labels = ["shepherd-kernel"]
    github.end(a)
    assert github.wake()
    (waiting,) = [run for run in github.runs.values() if run["status"] == "queued"]
    assert waiting["path"] == "kernel-orchestrator.lock.yml"
    # It begins a session of its own: that of the other scenario's Shepherd is not continued.
    assert github.continued() is None
