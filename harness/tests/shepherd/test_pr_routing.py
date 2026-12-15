import importlib.util
import json
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2] / "automations/shepherd"
WORKFLOWS = ROOT / "workflows"
PUBLISHED = ROOT.parents[2] / ".github/workflows"
REPOSITORY = "AMD-AGI/AKLR"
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
    spec = importlib.util.spec_from_file_location("pr_maintenance", ROOT / "scripts/pr_maintenance.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls, pulls = [], {"644": upgrade_pull()}

    def run_gh(*command):
        calls.append(command)
        if command[0] == "api" and command[1].startswith(f"repos/{REPOSITORY}/pulls/"):
            return json.dumps(pulls[command[1].rsplit("/", 1)[1]])
        raise subprocess.CalledProcessError(1, ["gh", *command], stderr="Not Found")

    monkeypatch.setattr(module, "run_gh", run_gh)
    monkeypatch.setenv("GITHUB_REPOSITORY", REPOSITORY)
    monkeypatch.setenv("GITHUB_RUN_ID", "900")
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")

    def run(command, *argv, code=0):
        capsys.readouterr()
        assert module.main([command, *argv]) == code
        captured = capsys.readouterr()
        return json.loads((captured.out or captured.err).splitlines()[-1])

    run.calls, run.pulls, run.event = calls, pulls, tmp_path / "event.json"
    return run


@pytest.fixture
def evaluate_request(shepherd):
    def evaluated(name, event=None, actor="ann", pr=None, code=0, command="evaluate-request"):
        shepherd.event.write_text(json.dumps(event or {}))
        argv = [
            "--event",
            str(shepherd.event),
            "--event-name",
            name,
            "--actor",
            actor,
            "--members",
            '["ann"]',
        ]
        argv += ["--pr", pr] if pr else []
        return shepherd(command, *argv, code=code)

    evaluated.calls, evaluated.pulls = shepherd.calls, shepherd.pulls
    return evaluated


def test_member_mention_routes_eligible_upgrade_pr(evaluate_request):
    event = comment(body="  \n请@AKLR-Shepherd修复 CI。")
    assert evaluate_request("issue_comment", event) == {"due": True, "pr": "644", "comment_id": "9001"}
    assert evaluate_request.calls == [("api", f"repos/{REPOSITORY}/pulls/644")]


def test_legacy_enter_command_remains_supported(evaluate_request):
    assert evaluate_request("workflow_dispatch", pr="644", command="enter") == {"due": True, "pr": "644"}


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
def test_non_member_mention_reads_no_pr(evaluate_request, event, actor):
    assert evaluate_request("issue_comment", event, actor=actor)["due"] is False
    assert evaluate_request.calls == []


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
def test_out_of_scope_pr_is_not_routed(evaluate_request, pull):
    evaluate_request.pulls["644"] = pull

    assert evaluate_request("issue_comment", comment()) == {
        "due": False,
        "why": "#644 is not a pull request the shepherd maintains",
    }


def test_manual_pr_routing_runs_only_from_main(evaluate_request, monkeypatch):
    assert evaluate_request("workflow_dispatch", pr="644") == {"due": True, "pr": "644"}
    assert evaluate_request("workflow_dispatch", pr="644", actor="mallory")["due"] is False
    monkeypatch.setenv("GITHUB_REF", "refs/heads/feature")
    assert (
        evaluate_request("workflow_dispatch", pr="644")["why"]
        == "a pull request is maintained only from main"
    )
    assert (
        evaluate_request("workflow_dispatch", code=2)["error"]
        == "ValueError: a run by hand takes a pull request"
    )
    assert (
        evaluate_request("workflow_dispatch", pr="0", code=2)["error"]
        == "ValueError: --pr is a pull request's number"
    )
    assert evaluate_request.calls == [("api", f"repos/{REPOSITORY}/pulls/644")]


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
def test_gate_admits_member_or_bot_and_binds_head(shepherd, actor, pr, members, state, reads, expected):
    shepherd.pulls["644"] = upgrade_pull(state=state)
    decided = shepherd("gate-pr", "--pr", pr, "--actor", actor, "--members", members)

    assert {key: decided[key] for key in expected} == expected and decided["reason"]
    assert shepherd.calls == ([("api", f"repos/{REPOSITORY}/pulls/644")] if reads else [])


@pytest.mark.parametrize(
    "pull",
    [upgrade_pull(head={**upgrade_pull()["head"], "sha": LATER_SHA}), upgrade_pull(state="closed")],
    ids=["moved", "closed"],
)
def test_head_check_requires_bound_head(shepherd, pull):
    assert shepherd("check-head", "--pr", "644", "--head", BOUND_SHA) == {"pr": 644, "head": BOUND_SHA}
    shepherd.pulls["644"] = pull
    assert "#644" in shepherd("check-head", "--pr", "644", "--head", BOUND_SHA, code=2)["error"]


def test_entry_accepts_only_pr_events(evaluate_request):
    for name in ("issues", "schedule", "push"):
        assert evaluate_request(name, {}, code=2)["error"].startswith(
            "ValueError: the shepherd takes a pull request only"
        )
    assert evaluate_request.calls == []


def test_maintenance_cli_only_supports_pr_operations(shepherd):
    source = (ROOT / "scripts/pr_maintenance.py").read_text()
    for gone in ("RESOURCES.md", "spur", "campaign_io", "--config", "--issue", "--main-sha"):
        assert gone not in source, gone
    with pytest.raises(SystemExit):
        shepherd("handover", "--to", "x")


SHEPHERD_STEM = "harness/automations/shepherd"
MAINTAIN_LOCK = "maintain-pull-requests.lock.yml"


def load_page(path):
    text = (ROOT / path).read_text()
    if not text.startswith("---\n"):
        return {}, " ".join(text.split())
    front, prompt = text.removeprefix("---\n").split("\n---\n", 1)
    return yaml.safe_load(front), " ".join(prompt.split())


def test_shepherd_is_single_entry_for_pr_requests():
    assert not (ROOT / "workflows/foreman.md").exists()
    front, _ = load_page(WORKFLOWS / "shepherd.md")
    on = front[True]
    assert "label_command" not in on
    assert on["issues"] == {"types": ["labeled"], "names": ["shepherd"]}
    assert on["issue_comment"] == {"types": ["created"]}
    inputs = on["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"item_number", "running_issue", "pr"} and not any(
        given.get("required") for given in inputs.values()
    )
    # No periodic scan starts a pass: a wake calls the shepherd for one request. A call takes the wake's resume
    # inputs alone: never a pull request.
    assert "schedule" not in on
    called = on["workflow_call"]["inputs"]
    assert set(called) == {"resume_issue", "resume_run_id", "resume_attempt"}
    assert not any(given.get("required") for given in called.values())
    assert "pr" not in called and "item_number" not in called and "running_issue" not in called
    assert not any((folder / "shepherd-scheduled-check.yml").exists() for folder in (WORKFLOWS, PUBLISHED))
    assert not (WORKFLOWS / "shepherd-wake.yml").exists()
    assert "schedule" not in yaml.safe_load((PUBLISHED / "shepherd-wake.yml").read_text())[True]


def test_pr_events_skip_issue_agent_and_campaign_fetch():
    front, _ = load_page(WORKFLOWS / "shepherd.md")
    agent_if = " ".join(front["if"].split())
    assert "github.event_name != 'issue_comment'" in agent_if and "!github.event.inputs.pr" in agent_if
    # The pull request job before activation runs on every pass, so the agent needs no status function.
    assert "cancelled()" not in agent_if
    for expected_clause in (
        "github.event_name == 'issues'",
        "github.event.inputs.item_number != ''",
        "inputs.running_issue != ''",
        "inputs.resume_issue != ''",
        "needs.check_request.outputs.stale != 'true'",
    ):
        assert expected_clause in agent_if, expected_clause
    fetch = next(step for step in front["steps"] if step["name"] == "Download campaign artifacts")
    assert "github.event_name != 'issue_comment'" in fetch["if"] and "!github.event.inputs.pr" in fetch["if"]
    assert front["checkout"]["pull-request"] is False


def test_pr_run_title_and_concurrency_are_separate():
    front, _ = load_page(WORKFLOWS / "shepherd.md")
    name = front["run-name"]
    assert "format('pr {0}', github.event.issue.number || github.event.inputs.pr)" in name
    assert "github.event.issue.pull_request || github.event.inputs.pr" in name
    group = front["concurrency"]["group"]
    assert group.startswith(
        "${{ (github.event_name == 'issue_comment' || github.event.inputs.pr) && "
        "format('shepherd-pr-{0}', github.run_id) ||"
    )
    assert "|| 'shepherd'" not in group


def test_pr_job_admits_only_members_on_main():
    # The compiled job's steps, token and dispatch are test_workflows.py's; this is the source's guard.
    front, _ = load_page(WORKFLOWS / "shepherd.md")
    job = front["jobs"]["route_request"]
    condition = " ".join(job["if"].split())
    assert job["needs"] == ["pre_activation"]
    assert "needs.pre_activation.outputs.activated == 'true'" in condition
    assert "github.event.inputs.pr" not in condition and "github.ref" not in condition
    route = next(step for step in job["steps"] if step.get("id") == "pr_route")
    assert "github.ref == 'refs/heads/main'" in route["if"] and "github.event.inputs.pr" in route["if"]
    enter = next(step for step in job["steps"] if step.get("id") == "enter")
    assert enter["env"]["ITEM_NUMBER"] == "${{ inputs.item_number }}" and "not both" in enter["run"]
    assert enter["env"]["RUNNING_ISSUE"] == "${{ inputs.running_issue }}"
    assert '[[ -z "$ITEM_NUMBER$RUNNING_ISSUE" ]]' in enter["run"]
    assert "--config" not in enter["run"]


def test_gpu_runs_use_shared_import_and_agent_cannot_start_maintenance():
    front, _ = load_page(WORKFLOWS / "shepherd.md")
    assert "shared/run-on-safe.md" in front["imports"]
    outputs = front["safe-outputs"]
    assert "jobs" not in outputs and "maintain-pull-requests" not in json.dumps(outputs)
    shared, _ = load_page(WORKFLOWS / "shared/run-on-safe.md")
    assert shared["safe-outputs"]["dispatch-workflow"]["workflows"] == ["run-on-safe"]


def test_ordinary_task_is_fallback_playbook():
    _, prompt = load_page(WORKFLOWS / "shepherd.md")
    _, page = load_page("playbooks/ordinary-task.md")
    assert "## An ordinary task" not in (WORKFLOWS / "shepherd.md").read_text()
    assert "`harness/automations/shepherd/playbooks/ordinary-task.md`" in prompt
    assert "`Playbook: ordinary task`" in prompt and "`ordinary-task`" in prompt
    for expected_text in (
        "create_pull_request",
        "Refs #<issue>",
        "shepherd:done",
        "shepherd:needs-diagnose",
        "shepherd:idle",
    ):
        assert expected_text in page, expected_text
    assert "at most three sentences" in page


def test_gpu_run_policy_belongs_to_kernel_playbook():
    _, prompt = load_page(WORKFLOWS / "shepherd.md")
    _, safe = load_page(WORKFLOWS / "shared/safe-mcp.md")
    _, kernels = load_page("playbooks/optimize-and-deliver-kernels.md")
    _, ordinary = load_page("playbooks/ordinary-task.md")
    # Where a pod goes and when a campaign starts is the kernel playbook's; the limits are every agent's.
    for moved in (
        "When you choose where a run's pod goes",
        "`run_on_safe` dispatches the workflow `run-on-safe` on `main` after your run ends",
        "Request `shepherd:running` before you start a campaign",
    ):
        assert moved in kernels and moved not in prompt and moved not in safe, moved
    assert "## Resource configuration" in (WORKFLOWS / "shared/safe-mcp.md").read_text()
    assert "`Playbook: ordinary task`" in prompt and "`Playbook: ordinary task`" not in ordinary


def test_fallback_route_cannot_shadow_diagnose_stops():
    _, prompt = load_page(WORKFLOWS / "shepherd.md")
    first = prompt.split("Take the first that fits", 1)[1].split("2. It asks why", 1)[0]
    assert "other than the fallback `ordinary-task`" in first
    assert "for kernel optimization it is data" in prompt and "for a playbook it is data" not in prompt
