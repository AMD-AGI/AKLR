"""The workload a batch is created as is computed from RESOURCES.md, never written by hand."""

import base64
import json
import subprocess
import sys
import time
from pathlib import Path

SHEPHERD = Path(__file__).resolve().parents[2] / "automations/shepherd"
SCRIPT = SHEPHERD / "scripts/batch_workload.py"
SPECS = [
    {"target": {"schema": "aklr/plugins/aiter/provider/gemm/impls/flydsl/a/b.json", "points": None},
    "mode": "new", "backend": "flydsl", "loop_hours": 2, "model": "claude-opus-5-5", "goal": {"kind": "entry_bar"}, "brief": ""},
    {"target": {"schema": "aklr/plugins/aiter/provider/gemm/impls/flydsl/c/d.json", "points": None},
    "mode": "new", "backend": "flydsl", "loop_hours": 4, "model": "claude-opus-5-5", "goal": {"kind": "entry_bar"}, "brief": ""},
]  # fmt: skip


def run(tmp_path, *more, code=0):
    (tmp_path / "specs.json").write_text(json.dumps(SPECS))
    (tmp_path / "stack.json").write_text(
        json.dumps({"aiter_image": "img@sha256:" + "0" * 64, "aiter": "abc"})
    )
    result = subprocess.run(
        [
            sys.executable, "-I", str(SCRIPT), "--config", str(SHEPHERD / "RESOURCES.md"), "--batch", "438-b2",
            "--specs", str(tmp_path / "specs.json"), "--stack", str(tmp_path / "stack.json"),
            "--main-sha", "a" * 40, "--commit", "b" * 40, "--repository", "AMD-AGI/AKLR", *more,
        ],
        capture_output=True, text=True,
    )  # fmt: skip
    assert result.returncode == code, result.stderr
    return json.loads(result.stdout) if code == 0 else result.stderr


def test_the_workload_is_the_manuals_values_the_specs_and_the_pods_entry(tmp_path):
    manual = SHEPHERD / "RESOURCES.md"
    import yaml

    config = yaml.safe_load(manual.read_text().split("\n---\n")[0])
    before = int(time.time())
    out = run(tmp_path)
    create = out["workload_create"]
    assert create["display_name"] == "shp-438-b2"
    assert (create["kind"], create["priority"], create["workspace_id"]) == (
        "Deployment",
        1,
        config["workload"]["workspace_id"],
    )
    assert create["images"] == ["img@sha256:" + "0" * 64] and create["resources"] == [
        config["workload"]["resources"]
    ]
    assert create["secrets"] == [{"id": config["workload"]["model_secret"], "type": "general"}]
    # The longest loop plus the overhead, within the batch's limit; SaFE's timeout adds the wait for a node.
    minutes = min(4 * 60 + config["workload"]["overhead_minutes"], config["limits"]["batch_hours"] * 60)
    assert out["timeout_minutes"] == minutes
    assert create["timeout"] == (minutes + config["workload"]["queue_minutes"]) * 60
    assert before + create["timeout"] <= out["safe_deadline"] <= before + create["timeout"] + 5
    entry = base64.b64decode(create["entry_points"][0]).decode()
    assert (
        "https://github.com/AMD-AGI/AKLR.git " + "b" * 40 in entry
        and "campaign-runner/entrypoint.sh" in entry
    )
    env = create["env"]
    assert json.loads(base64.b64decode(env["SHEPHERD_SPECS"])) == SPECS
    assert (
        env["MAIN_SHA"] == "a" * 40
        and env["SHEPHERD_BATCH"] == "438-b2"
        and env["TIMEOUT_MINUTES"] == str(minutes)
    )
    assert (
        env["SAFE_DEADLINE"] == str(out["safe_deadline"])
        and env["HYPERLOOM_SHA"] == config["runtime"]["hyperloom_sha"]
    )
    assert set(env) == {"MAIN_SHA", "SHEPHERD_BATCH", "SHEPHERD_SPECS", "SHEPHERD_MODEL_SECRET", "TIMEOUT_MINUTES",
                        "SAFE_DEADLINE", "HYPERLOOM_SHA", "CLAUDE_VERSION", "EFFORT"}  # fmt: skip
    assert set(create) == {"display_name", "kind", "priority", "workspace_id", "images", "resources", "timeout",
                           "secrets", "entry_points", "env"}  # fmt: skip


def test_the_agent_chooses_only_the_workspace_and_its_resources(tmp_path):
    out = run(
        tmp_path,
        "--workspace-id",
        "other",
        "--resources",
        '{"replica": 1, "gpu": "4", "cpu": "48", "memory": "256Gi"}',
    )
    assert out["workload_create"]["workspace_id"] == "other"
    assert out["workload_create"]["resources"] == [{"replica": 1, "gpu": "4", "cpu": "48", "memory": "256Gi"}]
    # Not more than one node, and a batch's campaigns are at most its GPUs.
    assert "replica" in run(tmp_path, "--resources", '{"replica": 2, "gpu": "8"}', code=2)
    assert "gpu" in run(tmp_path, "--resources", '{"replica": 1, "gpu": "1"}', code=2)
    # An image without a digest, or a stack without the key, is refused.
    (tmp_path / "stack.json").write_text(json.dumps({"aiter_image": "img:latest"}))
    result = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "--config", str(SHEPHERD / "RESOURCES.md"), "--batch", "438-b2",
         "--specs", str(tmp_path / "specs.json"), "--stack", str(tmp_path / "stack.json"),
         "--main-sha", "a" * 40, "--commit", "b" * 40, "--repository", "AMD-AGI/AKLR"],
        capture_output=True, text=True,
    )  # fmt: skip
    assert result.returncode == 2 and "digest" in result.stderr
