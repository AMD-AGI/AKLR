"""What the shepherd's agents read: its workflow sources, shared imports, playbooks and README.

The frontmatter, the compiled locks and run-on-safe's jobs are test_workflows.py's; this holds only what
the prose must say for an agent or an operator to act right.
"""

import re
from pathlib import Path

import pytest
import yaml

REPOSITORY = Path(__file__).resolve().parents[3]
SHEPHERD = REPOSITORY / "harness/automations/shepherd"
WORKFLOWS = SHEPHERD / "workflows"
SAFE_MCP = WORKFLOWS / "shared/safe-mcp.md"
DIAGNOSE_STOPS = WORKFLOWS / "diagnose-stops.md"
PLAYBOOK = SHEPHERD / "playbooks/optimize-and-deliver-kernels.md"
README = SHEPHERD / "README.md"
RUN_ON_SAFE = REPOSITORY / ".github/workflows/run-on-safe.yml"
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
    "safe/driver.py",
    "safe/run_in_pod.sh",
)
# The pages that tell an agent or an operator how to find a run's pod.
POD_PAGES = [PLAYBOOK, README, SAFE_MCP]


def squeezed(path):
    return " ".join(path.read_text().split())


@pytest.mark.parametrize("path", OWNED, ids=[str(path.relative_to(SHEPHERD)) for path in OWNED])
def test_no_source_names_a_removed_piece(path):
    text = path.read_text()
    assert [piece for piece in REMOVED if piece in text] == []


@pytest.mark.parametrize(
    ("title", "matches"),
    [
        ("shepherd-wake 123-2 completed", True),
        ("shepherd-wake 123-2 queue_timeout", False),
        ("shepherd-wake 123-0 completed", False),
    ],
    ids=["completed", "queue-deadline", "attempt-zero"],
)
def test_diagnose_stops_names_a_request_from_a_completed_wake_only(title, matches):
    literal = re.search(r"\.match\(/(\^shepherd-wake .*?\$)/\)", DIAGNOSE_STOPS.read_text()).group(1)
    assert bool(re.match(literal, title)) is matches


@pytest.mark.parametrize("path", [PLAYBOOK, README], ids=["playbook", "readme"])
def test_the_steps_a_page_tells_waiting_from_started_by_are_run_on_safes(path):
    steps = {step.get("name") for step in yaml.safe_load(RUN_ON_SAFE.read_text())["jobs"]["execute"]["steps"]}
    for name in ("Wait for SaFE pod", "Run campaigns as UID 65534"):
        assert f"`{name}`" in path.read_text() and name in steps, name


@pytest.mark.parametrize("path", [*POD_PAGES, DIAGNOSE_STOPS], ids=lambda path: path.name)
def test_a_pod_is_found_from_the_runs_record_and_never_from_a_log(path):
    text = squeezed(path)
    # The shepherd's pass has the index; diagnose-stops reads no artifact, so it has the Track link alone.
    assert ("`workload_id`" in text) is (path != DIAGNOSE_STOPS) and "`Track`" in text
    assert "Create SaFE workload" not in text and "`provision` log" not in text and "JSON line" not in text
    assert "step | " not in text, "a campaign's lines stay in the pod: its log_tail.txt is how they are read"


def test_the_readme_says_where_a_runs_pod_record_comes_from():
    text = squeezed(README)
    assert "`safe-workload-<run attempt>`" in text and "`workload.json`" in text
    assert "`index.json`" in text


@pytest.mark.parametrize(
    "phrase",
    [
        "USER_APIKEY",
        "SHEPHERD_SAFE_API_KEY",
        "Selected workflows",
        "registration_token",
        # runs-on is read before the job has its environment, so an environment's variable never routes it.
        "`SHEPHERD_SAFE_RUNNER` must be a repository or organization variable",
        # A group with queue: max holds at most 100 waiting runs; GitHub cancels any past that.
        "keeps at most 100 waiting",
        # A job waits for its self-hosted runner at most 24 hours.
        "waits 24 hours for a runner",
    ],
)
def test_readme_documents_the_safe_runner_and_its_queues(phrase):
    assert phrase in squeezed(README)
