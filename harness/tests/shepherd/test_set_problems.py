import importlib.util
import json
import os
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/set_problems.py"

spec = importlib.util.spec_from_file_location("set_problems", SCRIPT)
set_problems = importlib.util.module_from_spec(spec)
spec.loader.exec_module(set_problems)

ASK = "\nKernelForge: start"
WORDS = ("Set problems for Toy-1 on SGLang", "MI355X, 8K in / 1K out, concurrency 4, AKLR off")
PLAN = {
    "schema": "set-problems-plan/1",
    "status": "ready",
    "why": None,
    "point": {"key": "toy-1/mi355x/sglang", "gpus": 8},
    "workload": {"id": "8k1k"},
    "concurrency": 4,
    "mode": "disabled",
    "client": {"repo": "client", "sha": "c"},
}
TARGET = "toy-1/mi355x/sglang/8k1k/c4/disabled"


def run(run_id, status="completed", conclusion="success"):
    return {
        "id": run_id,
        "run_attempt": 1,
        "status": status,
        "conclusion": conclusion,
        "display_title": f"campaign #7 {TARGET}",
        "event": "workflow_dispatch",
        "head_branch": "main",
        "head_repository": {"full_name": "org/repo"},
    }


@pytest.fixture
def github(monkeypatch):
    """The issue's words and labels, and the dispatched runs of run-on-safe, as GitHub would answer."""
    state = {"issue": {"title": WORDS[0], "body": WORDS[1], "state": "open", "labels": []}, "runs": []}
    monkeypatch.setenv("GITHUB_REPOSITORY", "org/repo")
    monkeypatch.setattr(set_problems, "get_github_json", lambda path: state["issue"])
    monkeypatch.setattr(
        set_problems, "fetch_paginated_items", lambda path, key, query, pages: (state["runs"], None, True)
    )
    monkeypatch.setattr(
        set_problems.ps_request,
        "resolve",
        lambda text: PLAN if text.removesuffix(ASK) == "\n".join(WORDS) else {"status": "no_point"},
    )
    return state


def routing(tmp_path, monkeypatch, record, words=WORDS):
    (tmp_path / "proposed").mkdir(parents=True)
    (tmp_path / "proposed/request.json").write_text(json.dumps(record))
    monkeypatch.setenv("ISSUE", "7")
    monkeypatch.delenv("CAMPAIGN", raising=False)
    monkeypatch.setenv("SOURCE_SHA256", set_problems.source_sha256(*words))
    return tmp_path


def test_a_routing_pass_keeps_only_the_ready_plan_of_the_issue_s_words(tmp_path, monkeypatch, github):
    record = set_problems.record(7, *WORDS)
    ok = routing(tmp_path / "ok", monkeypatch, record)
    set_problems.check_plan(ok, os.environ, ["ws"])
    kept = json.loads((ok / "proposed/request.json").read_text())
    assert kept == record | {"source_sha256": set_problems.source_sha256(*WORDS)}
    # a record the agent changed
    changed = routing(tmp_path / "changed", monkeypatch, record | {"plan": PLAN | {"concurrency": 8}})
    with pytest.raises(ValueError, match="ready plan of the issue's words"):
        set_problems.check_plan(changed, os.environ, ["ws"])
    # words edited after the route read them
    edited = routing(tmp_path / "edited", monkeypatch, record)
    github["issue"]["body"] += " concurrency 8"
    with pytest.raises(ValueError, match="Issue changed during planning"):
        set_problems.check_plan(edited, os.environ, ["ws"])
    # words that name no point: a record, but not one to accept
    vague = ("Set problems", "for something")
    github["issue"] |= {"title": vague[0], "body": vague[1]}
    none = routing(tmp_path / "none", monkeypatch, set_problems.record(7, *vague), vague)
    with pytest.raises(ValueError, match="ready plan"):
        set_problems.check_plan(none, os.environ, ["ws"])


def continuation(tmp_path, monkeypatch, items, accepted=None):
    record = set_problems.record(7, *WORDS) | {"source_sha256": "s"}
    for name, doc in (("proposed/request.json", record), ("agent.json", {"items": items})):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(json.dumps(doc))
    (tmp_path / "campaign-progress").mkdir()
    (tmp_path / "campaign-progress/progress.json").write_text(json.dumps({"request": accepted or record}))
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    for name, value in (
        ("ISSUE", "7"),
        ("CAMPAIGN", "7"),
        ("REQUEST_RUN", "99"),
        ("AGENT_OUTPUT", str(tmp_path / "agent.json")),
    ):
        monkeypatch.setenv(name, value)


def dispatch(**changed):
    inputs = set_problems.ps_task.task(PLAN, 7, "99", "ws") | changed
    return {"type": "dispatch_workflow", "workflow_name": "run-on-safe", "inputs": inputs}


@pytest.mark.parametrize(
    "runs, items, match",
    [
        ([], [dispatch()], None),
        ([run(1, "completed", "failure")], [dispatch()], None),
        ([], [dispatch(cpu="8")], "its plan's task"),
        ([], [dispatch(workspace="other")], "allowed SaFE workspace"),
        ([], [dispatch(), dispatch()], "one run at a time"),
        ([run(1, "in_progress", None)], [dispatch()], "a run open or done"),
        ([run(1)], [dispatch()], "a run open or done"),
        ([run(1, "completed", "failure"), run(2, "completed", "cancelled")], [dispatch()], "had its 2 runs"),
    ],
)
def test_a_continuation_dispatches_its_plan_s_task_once_while_none_is_open_or_done(
    tmp_path, monkeypatch, github, runs, items, match
):
    github["runs"] = runs
    continuation(tmp_path, monkeypatch, items)
    if match is None:
        set_problems.check_plan(tmp_path, os.environ, ["ws"])
    else:
        with pytest.raises(ValueError, match=match):
            set_problems.check_plan(tmp_path, os.environ, ["ws"])


def test_an_accepted_request_does_not_change(tmp_path, monkeypatch, github):
    accepted = set_problems.record(7, *WORDS) | {"plan": PLAN | {"mode": "enabled"}}
    continuation(tmp_path, monkeypatch, [], accepted)
    with pytest.raises(ValueError, match="immutable"):
        set_problems.check_plan(tmp_path, os.environ, ["ws"])


def test_run_on_safe_runs_only_the_accepted_task_of_a_running_request_and_once(monkeypatch, github):
    accepted = set_problems.record(7, *WORDS)
    inputs = {**set_problems.ps_task.task(PLAN, 7, "99", "ws"), "cpu": "", "memory_gi": ""}
    github["issue"]["labels"] = [{"name": "shepherd:running"}]
    github["runs"] = [run(5, "in_progress", None)]
    assert set_problems.check_run(inputs, accepted, own_run=5) == PLAN
    for change, match in (
        ({"payload": inputs["payload"].replace("/c4/", "/c8/")}, "accepted plan's task"),
        ({"issue": "8"}, "issue"),
    ):
        with pytest.raises(ValueError, match=match):
            set_problems.check_run(inputs | change, accepted, own_run=5)
    github["runs"].append(run(4))
    with pytest.raises(ValueError, match="open or done"):
        set_problems.check_run(inputs, accepted, own_run=5)
    github["runs"][-1] = run(4, "completed", "failure")
    assert set_problems.check_run(inputs, accepted, own_run=5) == PLAN  # its second attempt
    github["runs"].append(run(3, "completed", "cancelled"))
    with pytest.raises(ValueError, match="had its 2 runs"):
        set_problems.check_run(inputs, accepted, own_run=5)  # a third
    del github["runs"][1:]
    github["issue"]["labels"] = []
    with pytest.raises(ValueError, match="shepherd:running"):
        set_problems.check_run(inputs, accepted, own_run=5)


MADE = {"issue": 7, "targets": [{"slug": "toy-1"}], "problem_set": {"run": 1}}
KEEP = {"type": "replace_label", "label_to_add": "shepherd:running", "label_to_remove": "shepherd:running"}
NOTE = {"type": "add_comment", "item_number": 7, "body": "Kernel Optimization"}


@pytest.mark.parametrize(
    "proposed, items, match",
    [
        (MADE, [NOTE, KEEP], None),
        (MADE | {"model": "another"}, [], "as the collector wrote it"),
        (None, [], "as the collector wrote it"),  # the record kept: its campaigns would never start
        (MADE, [dispatch()], "next pass dispatches"),
        (MADE, [KEEP | {"label_to_add": "shepherd:done"}], "stay running"),
    ],
)
def test_a_record_gives_way_to_its_problems_campaigns_only_as_collect_made_them(
    tmp_path, monkeypatch, github, proposed, items, match
):
    asking = set_problems.record(7, WORDS[0], WORDS[1] + ASK)
    continuation(tmp_path, monkeypatch, items, asking)
    path = tmp_path / "campaign-progress/progress.json"
    made = {"request": MADE, "table": f"{set_problems.problem_forge.MARK}\nthe problems"}
    path.write_text(json.dumps(json.loads(path.read_text()) | {"forge": made}))
    if proposed:
        (tmp_path / "proposed/request.json").write_text(json.dumps(proposed))
    if match:
        with pytest.raises(ValueError, match=match):
            set_problems.check_plan(tmp_path, os.environ, ["ws"])
        assert not (tmp_path / "output").exists()
        return
    set_problems.check_plan(tmp_path, os.environ, ["ws"])
    assert (tmp_path / "output").read_text() == "handed_over=true\n"
    comment = json.loads((tmp_path / "agent.json").read_text())["items"][0]["body"]
    assert comment.startswith("Kernel Optimization") and "the problems" in comment


def test_a_request_that_does_not_ask_starts_no_campaign_whatever_the_snapshot_and_the_agent_say(
    tmp_path, monkeypatch, github
):
    """The last gate of the hand-over, were the collector wrong: the accepted words did not ask."""
    continuation(tmp_path, monkeypatch, [])
    path = tmp_path / "campaign-progress/progress.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"forge": {"request": MADE, "table": "t"}}))
    (tmp_path / "proposed/request.json").write_text(json.dumps(MADE))
    with pytest.raises(ValueError, match="does not ask"):
        set_problems.check_plan(tmp_path, os.environ, ["ws"])
    path.write_text(json.dumps({"request": set_problems.record(7, *WORDS)}))  # and an agent alone
    with pytest.raises(ValueError, match="Wrong request"):
        set_problems.check_plan(tmp_path, os.environ, ["ws"])


@pytest.mark.parametrize(
    "ask, conclusion", [(ASK, "success"), (ASK, "failure"), ("", "success"), (" Optimize them.", "success")]
)
def test_collect_hands_over_a_succeeded_runs_problems_only_where_the_words_ask(
    tmp_path, monkeypatch, github, ask, conclusion
):
    github["runs"] = [run(5, conclusion=conclusion)]
    asked = []
    monkeypatch.setattr(
        set_problems,
        "forge",
        lambda request, state, root: asked.append(state["succeeded"]) or {"request": MADE},
    )
    accepted = set_problems.record(7, WORDS[0], WORDS[1] + ask) | {"plan": PLAN}
    (tmp_path / "request.json").write_text(json.dumps(accepted))
    args = ["--request", tmp_path / "request.json", "--out", tmp_path / "progress.json"]
    assert set_problems.main(["collect", *map(str, args), "--handover", str(tmp_path / "next.json")]) == 0
    state = json.loads((tmp_path / "progress.json").read_text())
    if ask == ASK and conclusion == "success":
        assert asked == [[5]] and json.loads((tmp_path / "next.json").read_text()) == MADE
    else:
        assert asked == [] and "forge" not in state and not (tmp_path / "next.json").exists()


def test_a_run_whose_problems_cannot_be_read_says_so_and_hands_nothing_over(monkeypatch, github, tmp_path):
    accepted = set_problems.record(7, WORDS[0], WORDS[1] + ASK)
    github["runs"] = [run(5) | {"head_sha": "b" * 40}]
    state = set_problems.progress(accepted)
    monkeypatch.setattr(
        set_problems, "fetch_paginated_items", lambda *a: ([], None, True)
    )  # its artifact expired
    assert "no artifact set-problems-1" in set_problems.forge(accepted, state, tmp_path)["error"]
