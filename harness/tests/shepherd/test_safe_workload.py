import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "automations/shepherd"
CONFIG = ROOT / "workflows/shared/safe-mcp.md"
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("safe_workload", ROOT / "scripts/safe/workload.py")
workload = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workload)

NOW = 1_800_000_000
WORKSPACE = "crusoe-hyperloom-dev"
WORKLOAD = {
    "workloadId": "shepherd-1-77-2",
    "displayName": "shepherd-77-2",
    "workspaceId": WORKSPACE,
    "userId": "user-1",
    "groupVersionKind": {"kind": "PyTorchJob"},
}


class FakeSafe:
    def __init__(self):
        self.created, self.deleted = [], []

    def request(self, method, path, body=None, tolerated=()):
        if path == "/users/self":
            return 200, {"id": "user-1"}
        if method == "POST":
            self.created.append(body)
            return 200, {"workloadId": body["workloadId"]}
        if path.startswith("/workloads?"):
            return 200, {"totalCount": 1, "items": [WORKLOAD]}
        if method == "DELETE":
            self.deleted.append(path)
        return 200, WORKLOAD


def run(monkeypatch, tmp_path, argv, **environ):
    fake = FakeSafe()
    monkeypatch.setattr(workload.client, "SafeClient", lambda config, environ: fake)
    monkeypatch.setattr(workload.time, "time", lambda: NOW)
    environ = {"GITHUB_REPOSITORY_ID": "1", "GITHUB_RUN_ID": "77", "SAFE_API_KEY": "key", **environ}
    return workload.main([*argv, "--config", str(CONFIG)], environ), fake


def provision(monkeypatch, tmp_path, gpus="2", minutes=None, targets=1, deadline=None, **inputs):
    stack = tmp_path / "stack.json"
    stack.write_text(json.dumps({"aiter_image": "aiter@sha256:" + "a" * 64}))
    payload = {"targets": [{}] * targets} | ({"deadline": deadline} if deadline else {})
    environ = {
        "SHEPHERD_INPUTS_JSON": json.dumps({"workspace": WORKSPACE, "payload": json.dumps(payload)} | inputs),
        "POD_GPUS": gpus,
        "MINIMUM_MINUTES": "305" if targets == 2 else "145",
        "REQUEST_DEADLINE": deadline,
        "GITHUB_RUN_ATTEMPT": "2",
        "GITHUB_OUTPUT": str(tmp_path / "output"),
    } | ({"POD_MINUTES": minutes} if minutes else {})
    return run(monkeypatch, tmp_path, ["provision", "--stack", str(stack)], **environ)


def at(minutes):
    return workload.time.strftime("%Y-%m-%dT%H:%M:%SZ", workload.time.gmtime(NOW + minutes * 60))


def test_sizes_default_per_gpu_and_given_sizes_have_no_cap(monkeypatch, tmp_path):
    code, fake = provision(monkeypatch, tmp_path, cpu="200", memory_gi=4096)

    assert code == 0
    assert fake.created[0]["resources"] == [
        {
            "replica": 1,
            "gpu": "2",
            "cpu": "200",
            "memory": "4096Gi",
            "sharedMemory": "32Gi",
            "ephemeralStorage": "72Gi",
        }
    ]
    assert (fake.created[0]["timeout"], fake.created[0]["pendingTimeout"]) == (360 * 60, 6 * 60 * 60)


def test_the_deadline_bounds_the_queue_and_lifetime_by_the_shortest_pod(monkeypatch, tmp_path):
    shortest = 305
    code, fake = provision(monkeypatch, tmp_path, targets=2, deadline=at(shortest + 50))

    assert code == 0
    assert (fake.created[0]["timeout"], fake.created[0]["pendingTimeout"]) == ((shortest + 50) * 60, 50 * 60)


@pytest.mark.parametrize(
    ("deadline", "minutes", "inputs"),
    [
        (305, None, {}),
        (None, "361", {}),
        (None, str(305 - 1), {}),
        (None, None, {"cpu": "0"}),
        (None, None, {"workspace": "elsewhere"}),
    ],
)
def test_a_pod_that_cannot_run_is_not_created(monkeypatch, tmp_path, deadline, minutes, inputs):
    deadline = None if deadline is None else at(deadline)
    code, fake = provision(monkeypatch, tmp_path, minutes=minutes, targets=2, deadline=deadline, **inputs)

    assert (code, fake.created) == (1, [])


@pytest.mark.parametrize("runner_id", ["", "aklr-shepherd-safe-fork-fjfgp"])
def test_cleanup_uses_only_the_attempts_workload(monkeypatch, tmp_path, runner_id):
    code, fake = run(
        monkeypatch, tmp_path, ["cleanup"], PROVISION_ATTEMPT="2", WORKSPACE=WORKSPACE, WORKLOAD_ID=runner_id
    )

    assert (code, fake.deleted) == (0, ["/workloads/shepherd-1-77-2"])


def test_book_and_campaign_use_their_own_admission_windows():
    config = workload.safe_config.read_config(CONFIG)
    inputs = {"workspace": WORKSPACE, "timeout_minutes": "120", "task": "book-verify"}
    assert workload.build_provision_plan(inputs, config, 8, {"PENDING_MINUTES": "150"})["pending"] == 150 * 60
    inputs["task"] = "optimize-and-deliver-kernels"
    with pytest.raises(workload.SafeRequestError, match="under"):
        workload.build_provision_plan(inputs, config, 8, {"MINIMUM_MINUTES": "145"})
