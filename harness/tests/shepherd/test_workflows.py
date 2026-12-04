"""The workflows' sources are under the shepherd; .github/workflows holds only what gh-aw compiled from them."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPOSITORY = Path(__file__).resolve().parents[3]
SHEPHERD = REPOSITORY / "harness/automations/shepherd"
SOURCES = sorted((SHEPHERD / "workflows").glob("*.md"))
LOCKS = REPOSITORY / ".github/workflows"


def test_every_source_has_its_lock_and_nothing_else_is_beside_either():
    assert SOURCES
    assert not list(LOCKS.glob("*.md")) and not list((SHEPHERD / "workflows").glob("*.lock.yml"))
    assert sorted(path.name for path in LOCKS.glob("*.lock.yml")) == [
        f"{path.stem}.lock.yml" for path in SOURCES
    ]


@pytest.mark.parametrize("source", SOURCES, ids=lambda path: path.stem)
def test_a_lock_needs_no_source_in_dot_github(source):
    front = yaml.safe_load(source.read_text().split("---")[1])
    # A run reads neither the source to check the lock against, nor the prompt: YAML reads the key `on` as True.
    assert front[True]["stale-check"] is False and front["inlined-imports"] is True
    assert f"name: {source.stem}\n" in source.read_text()
    assert ".github/workflows/" + source.name not in (LOCKS / f"{source.stem}.lock.yml").read_text()


def test_the_request_workflows_agent_reaches_safe_only_through_the_gateway_and_answers_through_a_safe_output():
    front = yaml.safe_load(
        (SHEPHERD / "workflows/optimize-and-deliver-kernels.md").read_text().split("---")[1]
    )
    allowed = front["safe-outputs"]["create-pull-request"]["allowed-files"]
    assert sorted(allowed) == ["aklr/plugins/aiter/provider/**", "harness/skills/kernel-optimization-book/**"]
    # A batch's machine is the agent's, through SaFE's MCP server: the gateway holds the key and the tool list.
    safe = front["mcp-servers"]["safe"]
    assert safe["url"].startswith("https://") and safe["url"].endswith("/safe-mcp/mcp")
    assert safe["headers"] == {"Authorization": "Bearer ${{ secrets.SHEPHERD_SAFE_API_KEY }}"}
    assert {"workload_create", "workload_get", "workload_pod_logs", "workload_delete"} <= set(safe["allowed"])
    # Workloads and what choosing their machine reads: nothing that manages a node, a cluster, a workspace or a key.
    assert not [
        tool for tool in safe["allowed"]
        if tool.split("_")[0] not in ("workload", "workspace", "flavor", "node", "secret", "user")
        or tool.split("_", 1)[1] not in ("create", "delete") + ("list", "get", "avail", "self", "events", "pod_logs", "logs")
        or (tool.split("_")[0] != "workload" and tool.split("_", 1)[1] in ("create", "delete"))
    ]  # fmt: skip
    # Its tools are commands: a batch's output goes from the pod's log to a file, never through the model.
    assert front["tools"]["cli-proxy"] is True
    assert front["tools"]["github"]["mode"] == "gh-proxy"
    # A batch's workload is computed, on the runner, from a copy of the manual the agent cannot write; the
    # agent's choice is the workspace alone.
    tool = front["mcp-scripts"]["batch_workload"]
    assert {name for name, field in tool["inputs"].items() if field.get("required")} == {"batch", "specs"}
    assert set(tool["inputs"]) == {"batch", "specs", "workspace_id", "resources"}
    assert "$RUNNER_TEMP/shepherd-tool" in tool["run"] and "GITHUB_WORKSPACE" not in tool["run"]
    assert "batch_workload.py" in front["steps"][1]["run"] and "stack.json" in front["steps"][1]["run"]
    # A pass reads much: gh-aw's default credit caps are not the shepherd's.
    assert front["max-ai-credits"] >= 2000 and front["max-daily-ai-credits"] >= 10000
    # The sandbox itself reaches neither SaFE nor the request records.
    assert not any("primus-safe" in host for host in front["network"]["allowed"])
    assert "sandbox" not in front
    # It answers through a safe output: the job that records runs after gh-aw's threat detection.
    answer = front["safe-outputs"]["jobs"]["answer-request"]
    assert {name for name, field in answer["inputs"].items() if field.get("required")} == {
        "issue",
        "rev",
        "message",
    }
    assert {"batch", "batches", "outcomes"} <= set(answer["inputs"])
    # gh-aw keeps one call of a custom job a run unless told, and its detection job succeeds whatever it found.
    assert answer["max"] >= 8 and "detection_success == 'true'" in answer["if"]
    assert "needs.agent.result == 'success'" in answer["if"]
    lock = yaml.safe_load((LOCKS / "optimize-and-deliver-kernels.lock.yml").read_text())["jobs"]
    record = lock["answer_request"]
    assert {"agent", "detection"} <= set(record["needs"]) and answer["if"] in record["if"]
    assert record["steps"][-1]["timeout-minutes"] <= 15
    # The key is the gateway's alone: kept out of the agent's sandbox, and in no job a script runs in.
    agent = {step.get("name"): json.dumps(step) for step in lock["agent"]["steps"]}
    assert "--exclude-env SHEPHERD_SAFE_API_KEY" in agent["Execute Claude Code CLI"]
    for name in ("gate", "answer_request", "progress", "detection"):
        assert "SHEPHERD_SAFE_API_KEY" not in json.dumps(lock[name])
    # A batch's model access is a SaFE secret's: no job hands the model's key to a script.
    assert "SHEPHERD_LLM_API_KEY" not in json.dumps([lock[name] for name in ("gate", "answer_request", "progress")])
    # The inbox reaches the agent on the runner: the repository's artifacts are public.
    assert "shepherd-inbox" not in json.dumps(lock)
    manual = (SHEPHERD / "RESOURCES.md").read_text().split("\n---\n")[0]
    work = yaml.safe_load(manual)["execution"]["work_dir"]
    assert work.startswith("/var/tmp/") and "upload-artifact" not in json.dumps(lock["gate"])
    # The agent is handed what is still as its gate saw it, and is not started when that is nothing.
    hand = front["steps"][0]["run"]
    assert "shepherd.py handover" in hand and "--to /tmp/gh-aw/agent/shepherd" in hand
    assert '"type":"noop"' in hand and "${GH_AW_SAFE_OUTPUTS:?" in hand
    # No job on the runner runs what an agent left in its checkout: each empties it before it checks out.
    doctor = yaml.safe_load((LOCKS / "diagnose-shepherd-stops.lock.yml").read_text())["jobs"]
    jobs = [lock[name] for name in ("gate", "agent", "detection", "answer_request", "progress")]
    for job in [*jobs, doctor["agent"], doctor["detection"]]:
        names = [step.get("name") for step in job["steps"]]
        assert names.index("Start from an empty workspace") < min(
            index for index, step in enumerate(job["steps"]) if "actions/checkout" in step.get("uses", "")
        )
    # The owner is told where the request stands whatever the detection found, after an agent that ran.
    assert lock["progress"]["if"] == "always() && needs.agent.result != 'skipped'"
    # The agent's step may use its whole time and still leave the job the minutes to set up and upload its output.
    assert lock["agent"]["timeout-minutes"] >= front["timeout-minutes"] + 15
    # Closing an issue that is not a request starts no job: `names` filters only the labeled events.
    assert "contains(github.event.issue.labels.*.name, 'shepherd')" in lock["pre_activation"]["if"]
    # The scripts the agent runs are standard library only: its sandbox reaches no package index.
    assert "python" not in front["network"]["allowed"]


@pytest.mark.skipif(
    not shutil.which("gh") or subprocess.run(["gh", "aw", "version"], capture_output=True).returncode != 0,
    reason="gh-aw is not installed",
)
def test_the_locks_are_what_the_sources_compile_to():
    check = subprocess.run(
        [SHEPHERD / "scripts/compile_workflows.sh", "--check"], capture_output=True, text=True
    )
    assert check.returncode == 0, check.stderr[-2000:]
