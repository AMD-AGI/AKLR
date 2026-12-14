"""What the shepherd's agents read: its workflow sources, shared imports, playbooks and README."""

import re
from pathlib import Path

import pytest
import yaml

REPOSITORY = Path(__file__).resolve().parents[3]
SHEPHERD = REPOSITORY / "harness/automations/shepherd"
WORKFLOWS = SHEPHERD / "workflows"
SAFE_MCP = WORKFLOWS / "shared/safe-mcp.md"
RUN_ON_SAFE = WORKFLOWS / "shared/run-on-safe.md"
SHEPHERD_SOURCE = WORKFLOWS / "shepherd.md"
DOCTOR = WORKFLOWS / "diagnose-stops.md"
PLAYBOOK = SHEPHERD / "playbooks/optimize-and-deliver-kernels.md"
README = SHEPHERD / "README.md"
OWNED = sorted([*WORKFLOWS.rglob("*.md"), *(SHEPHERD / "playbooks").glob("*.md"), README])
REMOVED = (
    "cancel_safe_workload",
    "cancel-safe-workload",
    "queue_timeout",
    "shepherd-queue-timeout",
    "jitconfig",
    "start_jit_runner",
    "shepherd-jit",
    "resume_reason",
    "permission-administration",
)
SAFE_READS = [
    "workspace_list",
    "workspace_get",
    "flavor_list",
    "flavor_avail",
    "node_list",
    "node_status",
    "workload_list",
    "workload_events",
    "workload_logs",
    "workload_pod_containers",
    "workload_pod_logs",
]
STARTED_STEP, POD_WAIT_STEP = "Run campaigns as UID 65534", "Wait for SaFE pod"


def split(path):
    _, frontmatter, body = path.read_text().split("---\n", 2)
    return yaml.safe_load(frontmatter), body


@pytest.mark.parametrize("path", OWNED, ids=[str(path.relative_to(SHEPHERD)) for path in OWNED])
def test_no_source_names_a_removed_piece(path):
    text = path.read_text()
    assert [piece for piece in REMOVED if piece in text] == []


def test_run_on_safe_grants_only_the_dispatch():
    safe_outputs = split(RUN_ON_SAFE)[0]["safe-outputs"]
    assert "jobs" not in safe_outputs
    assert safe_outputs["dispatch-workflow"] == {
        "workflows": ["run-on-safe"],
        "target-ref": "main",
        "max": 32,
    }


def test_safe_mcp_is_optional_and_read_only():
    frontmatter, body = split(SAFE_MCP)
    server = frontmatter["mcp-servers"]["primus-safe"]
    assert server["required"] is False
    assert server["type"] == "http"
    assert server["url"] == "https://global.primus-safe.amd.com/api/v1/safe-mcp/mcp"
    assert server["headers"] == {"Authorization": "Bearer ${{ secrets.SHEPHERD_SAFE_API_KEY }}"}
    assert server["allowed"] == SAFE_READS
    writes = ("create", "delete", "update", "patch", "stop", "submit")
    assert [tool for tool in server["allowed"] if any(verb in tool for verb in writes)] == []
    assert "SaFE could not be read" in body


def test_shepherd_resumes_a_run_attempt_only():
    frontmatter = split(SHEPHERD_SOURCE)[0]
    on = frontmatter.get("on", frontmatter.get(True))
    assert sorted(on["workflow_call"]["inputs"]) == ["resume_attempt", "resume_issue", "resume_run_id"]
    assert "global.primus-safe.amd.com" in frontmatter["network"]["blocked"]
    assert {"shared/safe-mcp.md", "shared/run-on-safe.md"} <= set(frontmatter["imports"])


@pytest.mark.parametrize(
    ("title", "matches"),
    [
        ("shepherd-wake 123-2 completed", True),
        ("shepherd-wake 123-2 queue_timeout", False),
        ("shepherd-wake 123-0 completed", False),
    ],
    ids=["completed", "queue-deadline", "attempt-zero"],
)
def test_doctor_names_a_request_from_a_completed_wake_only(title, matches):
    frontmatter, _ = split(DOCTOR)
    assert "shared/safe-mcp.md" in frontmatter["imports"]
    literal = re.search(r"\.match\(/(\^shepherd-wake .*?\$)/\)", DOCTOR.read_text()).group(1)
    assert bool(re.match(literal, title)) is matches


@pytest.mark.parametrize("path", [PLAYBOOK, README], ids=["playbook", "readme"])
def test_started_means_the_campaign_step(path):
    text = path.read_text()
    assert STARTED_STEP in text
    assert POD_WAIT_STEP in text


@pytest.mark.parametrize("path", [PLAYBOOK, README, DOCTOR], ids=["playbook", "readme", "doctor"])
def test_a_deleted_pod_is_matched_from_its_runs_provision_log(path):
    text = " ".join(path.read_text().split())
    assert "`Start the pod`" in text and "`workload_name`" in text
    assert "deleted" in text


def test_the_playbook_matches_the_exact_attempt_and_keeps_both_links():
    text = " ".join(PLAYBOOK.read_text().split())
    assert "`workload_name` is exactly `shepherd-<run id>-<attempt>`" in text
    assert "never wait for it to appear" in text
    assert "Keep both links of a matched run" in text


@pytest.mark.parametrize(
    "phrase",
    [
        "SHEPHERD_SAFE_RUNNER",
        "aklr-shepherd-safe",
        "USER_APIKEY",
        "SHEPHERD_SAFE_API_KEY",
        "Selected workflows",
        "registration_token",
    ],
)
def test_readme_documents_the_safe_runner(phrase):
    assert phrase in README.read_text()
