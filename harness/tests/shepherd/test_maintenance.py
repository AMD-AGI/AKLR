import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2] / "automations/shepherd"
REPOSITORY = ROOT.parents[2]
TARGET = "${{ needs.gate.outputs.pr }}"
TRUSTED_BOTS = [
    "aklr-shepherd[bot]",
    "aklr-shepherd",
    "copilot-pull-request-reviewer[bot]",
    "copilot-pull-request-reviewer",
]


def load_workflow():
    source = (ROOT / "workflows/maintain-pull-requests.md").read_text().removeprefix("---\n")
    front, prompt = source.split("\n---\n", 1)
    lock = (REPOSITORY / ".github/workflows/maintain-pull-requests.lock.yml").read_text()
    return yaml.safe_load(front), " ".join(prompt.split()), yaml.safe_load(lock), lock


def safe_output_config(lock):
    return json.loads(
        next(
            step["env"]["GH_AW_SAFE_OUTPUTS_HANDLER_CONFIG"]
            for step in lock["jobs"]["safe_outputs"]["steps"]
            if "GH_AW_SAFE_OUTPUTS_HANDLER_CONFIG" in step.get("env", {})
        )
    )


def test_maintenance_queues_behind_the_stack_upgrade_in_one_concurrency_group():
    upgrade = yaml.safe_load(
        (REPOSITORY / ".github/workflows/fortnightly-stack-upgrade.lock.yml").read_text()
    )
    group = upgrade["concurrency"]["group"].replace("${{ github.workflow }}", upgrade["name"])
    assert load_workflow()[2]["concurrency"] == {"group": group, "queue": "max"}


def test_maintenance_reads_only_this_repository_through_github_mcp():
    front, _, lock, lock_text = load_workflow()
    github = front["tools"]["github"]
    assert github == {
        "mode": "local",
        "toolsets": ["pull_requests", "actions"],
        "min-integrity": "approved",
        "allowed-repos": "${{ github.repository }}",
        "trusted-users": TRUSTED_BOTS,
    }
    assert '"repos": [ "${{ github.repository }}" ]' in " ".join(lock_text.split())
    assert ",".join(TRUSTED_BOTS) in lock_text
    compiled = " ".join(lock_text.split())
    for text in (
        "pull_request_read",
        "get_reviews",
        "get_comments",
        "get_review_comments",
        "pageInfo",
        "get_job_logs",
    ):
        assert text in compiled
    assert "totalCount" in compiled and "total_count" in compiled and "report_incomplete" in compiled


def test_maintenance_writes_only_native_safe_outputs_to_the_bound_upgrade_pull_request():
    front, _, lock, _ = load_workflow()
    outputs = front["safe-outputs"]
    assert set(outputs) == {
        "push-to-pull-request-branch",
        "update-pull-request",
        "add-comment",
        "reply-to-pull-request-review-comment",
        "resolve-pull-request-review-thread",
        "mentions",
    }
    handlers = safe_output_config(lock)
    for name in (
        "push_to_pull_request_branch",
        "update_pull_request",
        "add_comment",
        "reply_to_pull_request_review_comment",
        "resolve_pull_request_review_thread",
    ):
        assert handlers[name]["target"] == TARGET and handlers[name]["required_labels"] == ["upgrade-stack"]
    push = handlers["push_to_pull_request_branch"]
    assert push["if_no_changes"] == "error" and push["fallback_as_pull_request"] is False
    assert push["allowed_files"] == ["aklr/plugins/**", "tests/plugins/**", "docs/**", "stack.json"]
    assert push["protected_files_policy"] == "blocked" and push["protect_top_level_dot_folders"] is True
    assert set(front["permissions"].values()) == {"read"} and "jobs" not in outputs
    jobs = lock["jobs"]
    assert "needs.head_check.result == 'success'" in jobs["safe_outputs"]["if"]
    assert jobs["head_check"]["if"] == (
        "${{ needs.detection.result == 'success' && needs.detection.outputs.detection_success == 'true' && "
        "(needs.gate.outputs.due == 'true') }}"
    )
    assert {"push_refused", "incomplete", "doctor"}.isdisjoint(jobs)


def test_maintenance_orders_writes_by_native_dependencies_and_never_invents_a_commit():
    _, _, _, lock_text = load_workflow()
    compiled = " ".join(lock_text.split())
    for text in (
        "push_to_pull_request_branch",
        "reply_to_pull_request_review_comment",
        "resolve_pull_request_review_thread",
        "output_id",
        "depends-on",
        "activation comment",
        "Never write a commit SHA",
    ):
        assert text in compiled, text


def test_maintenance_uses_trusted_main_skills_and_shared_workflow_checks():
    front, _, lock, lock_text = load_workflow()
    assert front["if"] == "github.ref == 'refs/heads/main'" == front["jobs"]["gate"]["if"]
    assert front["checkout"]["pull-request"] is False and "Checkout PR branch" not in json.dumps(lock)
    assert front["imports"] == [
        "shared/shepherd.md",
        "shared/code-lint.md",
    ]
    assert front["skills"] == [
        "harness/skills/babysit-pr",
        "harness/skills/root-cause-fix",
        "harness/skills/tdd",
        "harness/skills/upgrade-stack",
    ]
    for path in front["skills"]:
        assert (REPOSITORY / path / "SKILL.md").exists()
    compiled = " ".join(lock_text.split())
    for text in (
        ".claude/skills/<name>/SKILL.md",
        "report_incomplete",
        "AGENTS.md",
        "tests/AGENTS.md",
    ):
        assert text in compiled
    assert "harness/skills/<name>/SKILL.md" not in compiled
    assert "Checks Before a Push" in compiled
    handover = front["steps"][0]["run"]
    assert "GH_REPO" not in front["steps"][0]["env"]
    assert "trusted" not in handover
    assert "failed-steps.log" not in handover and "artifacts" not in handover


def test_maintenance_uses_the_shepherd_cli_to_gate_and_check_the_bound_head():
    _, _, lock, _ = load_workflow()
    jobs = lock["jobs"]
    gate = next(step for step in jobs["gate"]["steps"] if step.get("id") == "decide")
    check = jobs["head_check"]["steps"][-1]
    for job in (jobs["gate"], jobs["head_check"]):
        assert job["env"]["SHEPHERD"] == "harness/automations/shepherd/scripts/shepherd.py"
        assert job["env"]["POLICY"] == "harness/automations/shepherd/RESOURCES.md"
    for command in (gate["run"], check["run"]):
        assert '"$SHEPHERD"' in command and '--config "$POLICY"' in command
    assert "gate-pr" in gate["run"] and '--pr "$PR"' in gate["run"]
    assert '--actor "$GITHUB_TRIGGERING_ACTOR"' in gate["run"]
    assert (
        "check-head" in check["run"] and '--pr "$PR"' in check["run"] and '--head "$HEAD_SHA"' in check["run"]
    )
    for command in (gate["run"], check["run"]):
        assert '--comment-id "$COMMENT_ID"' in command and '--members "$MEMBERS"' in command
    assert gate["env"]["COMMENT_ID"] == "${{ inputs.comment_id }}"
    assert check["env"]["COMMENT_ID"] == "${{ needs.gate.outputs.comment_id }}"
    assert jobs["gate"]["outputs"]["comment_id"] == "${{ steps.decide.outputs.comment_id }}"
