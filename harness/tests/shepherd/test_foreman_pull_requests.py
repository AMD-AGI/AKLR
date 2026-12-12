import importlib.util
import json
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2] / "automations/shepherd"
REPOSITORY, MAIN = "AMD-AGI/AKLR", "a" * 40
BOT, BOUND_SHA, LATER_SHA = "aklr-shepherd[bot]", "fc967b24ee6f565b7f1f6cb147f2e242df1bbbad", "e" * 40
ISSUE_URL = f"https://api.github.com/repos/{REPOSITORY}/issues/644"


def upgrade_pull(**changes):
    pull = {
        "number": 644,
        "issue_url": ISSUE_URL,
        "state": "open",
        "user": {"login": "aklr-shepherd[bot]", "type": "Bot"},
        "base": {"ref": "main", "repo": {"full_name": REPOSITORY}},
        "head": {
            "ref": "upgrade-stack/sglang-v1.0.0-vllm-v0.35.0",
            "sha": BOUND_SHA,
            "repo": {"full_name": REPOSITORY},
        },
        "labels": [{"name": "ci:gpu"}, {"name": "upgrade-stack"}],
    }
    return pull | changes


def comment(body="@aklr-shepherd", author="ann", kind="User", sender="ann", action="created", pull=True):
    issue = {"number": 644, "user": {"login": "aklr-shepherd[bot]"}}
    if pull:
        issue["pull_request"] = {"url": f"https://api.github.com/repos/{REPOSITORY}/pulls/644"}
    return {
        "action": action,
        "comment": {"id": 9001, "body": body, "user": {"login": author, "type": kind}},
        "issue": issue,
        "repository": {"full_name": REPOSITORY},
        "sender": {"login": sender, "type": "User"},
    }


@pytest.fixture
def shepherd(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("shepherd_pull_requests", ROOT / "scripts/shepherd.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = yaml.safe_load((ROOT / "RESOURCES.md").read_text().split("\n---\n")[0])
    config["execution"].update(state_dir=str(tmp_path / "state"), work_dir=str(tmp_path / "work"))
    (tmp_path / "RESOURCES.md").write_text("---\n" + yaml.safe_dump(config) + "---\n")
    calls, pulls = [], {"644": upgrade_pull()}

    def gh(*command):
        calls.append(command)
        if command[0] == "api" and command[1].startswith(f"repos/{REPOSITORY}/pulls/"):
            return json.dumps(pulls[command[1].rsplit("/", 1)[1]])
        raise subprocess.CalledProcessError(1, ["gh", *command], stderr="Not Found")

    monkeypatch.setattr(module, "gh", gh)
    monkeypatch.setenv("GITHUB_REPOSITORY", REPOSITORY)
    monkeypatch.setenv("GITHUB_RUN_ID", "900")
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")

    def run(command, *argv, code=0):
        capsys.readouterr()
        assert module.main([command, "--config", str(tmp_path / "RESOURCES.md"), *argv]) == code
        captured = capsys.readouterr()
        return json.loads((captured.out or captured.err).splitlines()[-1])

    run.calls, run.pulls, run.event = calls, pulls, tmp_path / "event.json"
    return run


@pytest.fixture
def foreman(shepherd):
    def enter(name, event=None, actor="ann", pr=None, issue=None, code=0):
        shepherd.event.write_text(json.dumps(event or {}))
        argv = ["--event", str(shepherd.event), "--event-name", name, "--actor", actor]
        argv += ["--members", '["ann"]', "--main-sha", MAIN]
        argv += ["--pr", pr] if pr else []
        argv += ["--issue", issue] if issue else []
        return shepherd("enter", *argv, code=code)

    enter.calls, enter.pulls = shepherd.calls, shepherd.pulls
    return enter


def test_a_members_mention_routes_an_eligible_stack_upgrade_pull_request(foreman):
    event = comment(body="  \n请@AKLR-Shepherd修复 CI。")
    assert foreman("issue_comment", event) == {"due": True, "pr": "644", "comment_id": "9001"}
    assert foreman.calls == [("api", f"repos/{REPOSITORY}/pulls/644")]


@pytest.mark.parametrize(
    ("event", "actor"),
    [
        (comment(body="please fix"), "ann"),
        (comment(body="@aklr-shepherd-bot please"), "ann"),
        (comment(action="edited"), "ann"),
        (comment(pull=False), "ann"),
        (comment(author="mallory"), "ann"),
        (comment(sender="mallory"), "ann"),
        (comment(), "mallory"),
        (comment(kind="Bot"), "ann"),
        (comment(author="ann[bot]", kind="User"), "ann"),
    ],
    ids=["no-mention", "longer-login", "edited", "issue", "author", "sender", "actor", "bot", "bot-login"],
)
def test_a_comment_that_is_not_a_human_members_mention_reads_no_pull_request(foreman, event, actor):
    assert foreman("issue_comment", event, actor=actor)["due"] is False and foreman.calls == []


@pytest.mark.parametrize(
    "pull",
    [
        upgrade_pull(state="closed"),
        upgrade_pull(user={"login": "ann", "type": "User"}),
        upgrade_pull(base={"ref": "release", "repo": {"full_name": REPOSITORY}}),
        upgrade_pull(head={**upgrade_pull()["head"], "repo": {"full_name": "fork/AKLR"}}),
        upgrade_pull(head={**upgrade_pull()["head"], "repo": None}),
        upgrade_pull(head={**upgrade_pull()["head"], "ref": "feature/sglang"}),
        upgrade_pull(labels=[{"name": "ci:gpu"}]),
    ],
    ids=["closed", "human-author", "other-base", "fork", "deleted-fork", "other-branch", "no-label"],
)
def test_a_pull_request_outside_the_maintained_scope_is_not_routed(foreman, pull):
    foreman.pulls["644"] = pull

    assert foreman("issue_comment", comment()) == {
        "due": False,
        "why": "#644 is not a pull request the shepherd maintains",
    }


def test_a_member_routes_a_pull_request_by_hand_only_from_main(foreman, monkeypatch):
    assert foreman("workflow_dispatch", pr="644") == {"due": True, "pr": "644"}
    assert foreman("workflow_dispatch", pr="644", actor="mallory")["due"] is False
    monkeypatch.setenv("GITHUB_REF", "refs/heads/feature")
    assert foreman("workflow_dispatch", pr="644")["why"] == "a pull request is maintained only from main"
    assert foreman("workflow_dispatch", pr="644", issue="5", code=2)["error"] == (
        "ValueError: a run takes an issue or a pull request, not both"
    )
    assert (
        foreman("workflow_dispatch", pr="0", code=2)["error"] == "ValueError: --pr is a pull request's number"
    )
    assert foreman.calls == [("api", f"repos/{REPOSITORY}/pulls/644")]


@pytest.mark.parametrize(
    ("actor", "pr", "members", "state", "reads", "expected"),
    [
        (BOT, "644", "[]", "open", True, {"due": True, "pr": 644, "head": BOUND_SHA}),
        ("ann", "644", '["ann", "bob"]', "open", True, {"due": True, "pr": 644, "head": BOUND_SHA}),
        ("mallory", "644", '["ann", "bob"]', "open", False, {"due": False, "pr": None, "head": None}),
        ("ann", "644", '["ann", 7]', "open", False, {"due": False, "pr": None, "head": None}),
        (BOT, "644 ", "[]", "open", False, {"due": False, "pr": None, "head": None}),
        (BOT, "644", "[]", "closed", True, {"due": False, "pr": None, "head": None}),
    ],
    ids=["bot", "member", "stranger", "bad-members", "not-a-number", "ineligible"],
)
def test_the_gate_admits_a_member_or_the_bot_and_binds_an_eligible_pull_requests_head(
    shepherd, actor, pr, members, state, reads, expected
):
    shepherd.pulls["644"] = upgrade_pull(state=state)
    decided = shepherd("gate-pr", "--pr", pr, "--actor", actor, "--members", members)

    assert {key: decided[key] for key in expected} == expected and decided["reason"]
    assert shepherd.calls == ([("api", f"repos/{REPOSITORY}/pulls/644")] if reads else [])


@pytest.mark.parametrize(
    "pull",
    [upgrade_pull(head={**upgrade_pull()["head"], "sha": LATER_SHA}), upgrade_pull(state="closed")],
    ids=["moved", "closed"],
)
def test_the_check_before_writing_passes_only_while_the_pull_request_is_at_the_bound_head(shepherd, pull):
    assert shepherd("check-head", "--pr", "644", "--head", BOUND_SHA) == {"pr": 644, "head": BOUND_SHA}
    shepherd.pulls["644"] = pull
    assert "#644" in shepherd("check-head", "--pr", "644", "--head", BOUND_SHA, code=2)["error"]
