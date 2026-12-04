"""Exercise safe.py against a fake SaFE API on this host."""

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/safe.py"
KEY = "safe-key-0123456789"


class FakeSafe(BaseHTTPRequestHandler):
    """Workloads by ID; `logs` holds each one's pod log, `gateway` the 404s a gateway answers first,
    `secrets` the workspaces each secret is bound to."""

    workloads, logs, calls, gateway, secrets = {}, {}, [], 0, {}

    def log_message(self, *args):
        pass

    def answer(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def handle_one(self, method):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        FakeSafe.calls.append((method, self.path, body))
        if self.headers.get("Authorization") != f"Bearer {KEY}":
            return self.answer(401, {"errorCode": "Primus.00401", "errorMessage": "who are you"})
        if FakeSafe.gateway:
            FakeSafe.gateway -= 1
            return self.answer(404, {"message": "no route"})
        if self.path.startswith("/api/v1/secrets/"):
            secret = self.path.removeprefix("/api/v1/secrets/")
            if secret not in self.secrets:
                return self.answer(404, {"errorCode": "Primus.00404", "errorMessage": "not found"})
            return self.answer(200, {"secretId": secret, "workspaceIds": self.secrets[secret]})
        name = self.path.removeprefix("/api/v1/workloads").strip("/").split("/")[0].split("?")[0]
        if method == "POST":
            payload = json.loads(body)
            self.workloads[payload["workloadId"]] = payload
            return self.answer(200, {"workloadId": payload["workloadId"]})
        if name not in self.workloads:
            return self.answer(404, {"errorCode": "Primus.00404", "errorMessage": "not found"})
        if method == "DELETE":
            del self.workloads[name]
            return self.answer(200, {})
        if "/logs" in self.path:
            lines = int(self.path.split("tailLines=")[1])
            return self.answer(200, {"logs": self.logs.get(name, [])[-lines:]})
        running = name in self.logs
        pods = [{"podId": f"{name}-pod", "phase": "Running"}] if running else []
        return self.answer(200, {"phase": "Running" if running else "Pending", "message": "", "pods": pods})

    def do_GET(self):
        self.handle_one("GET")

    def do_POST(self):
        self.handle_one("POST")

    def do_DELETE(self):
        self.handle_one("DELETE")


@pytest.fixture
def safe(monkeypatch):
    spec = importlib.util.spec_from_file_location("safe", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    FakeSafe.workloads, FakeSafe.logs, FakeSafe.calls, FakeSafe.gateway, FakeSafe.secrets = {}, {}, [], 0, {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeSafe)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield lambda key=KEY: module.Safe(f"http://127.0.0.1:{server.server_port}", key=key)
    server.shutdown()


def test_a_workload_is_created_once_read_and_deleted_until_safe_has_none(safe):
    client = safe()
    assert client.state("shp-5-b1") is None
    client.create({"workloadId": "shp-5-b1", "displayName": "shp-5-b1", "env": {"MAIN_SHA": "a" * 40}})
    assert FakeSafe.workloads["shp-5-b1"]["env"] == {"MAIN_SHA": "a" * 40}
    # A second create of the name would be a second node: the name is the batch's.
    with pytest.raises(ValueError, match="exists"):
        client.create({"workloadId": "shp-5-b1"})
    state = client.state("shp-5-b1")
    assert state["phase"] == "Pending" and client.log("shp-5-b1", state, 50) == []
    FakeSafe.logs["shp-5-b1"] = [f"step | line {number}" for number in range(100)]
    state = client.state("shp-5-b1")
    assert client.log("shp-5-b1", state, 3) == ["step | line 97", "step | line 98", "step | line 99"]
    client.delete("shp-5-b1")
    assert client.state("shp-5-b1") is None and "shp-5-b1" not in FakeSafe.workloads
    # Deleting what SaFE does not have is no error: a cleanup runs whatever came before.
    client.delete("shp-5-b1")


def test_a_workload_whose_secret_its_workspace_has_not_is_not_created(safe):
    # SaFE accepts such a workload and never starts its pod: the node it waited for is held to the time limit.
    client = safe()
    FakeSafe.secrets = {"shepherd-model": ["crusoe-hyperloom-cicd"], "everywhere": []}
    secret = {"id": "shepherd-model", "type": "general"}
    payload = {"workloadId": "shp-5-b1", "workspaceId": "crusoe-amd-burst", "secrets": [secret]}
    with pytest.raises(ValueError, match="shepherd-model is not bound to the workspace crusoe-amd-burst"):
        client.create(payload)
    with pytest.raises(ValueError, match="SaFE has no secret gone"):
        client.create({**payload, "secrets": [{"id": "gone", "type": "general"}]})
    assert not FakeSafe.workloads
    # A secret bound to no workspace is the cluster's.
    client.create({**payload, "secrets": [{"id": "everywhere", "type": "general"}]})
    client.create({**payload, "workloadId": "shp-5-b2", "workspaceId": "crusoe-hyperloom-cicd"})
    assert sorted(FakeSafe.workloads) == ["shp-5-b1", "shp-5-b2"]


def test_a_gateways_404_is_not_taken_for_a_missing_workload(safe):
    client = safe()
    client.create({"workloadId": "shp-5-b1"})
    FakeSafe.gateway = 2
    assert client.state("shp-5-b1")["phase"] == "Pending"


def test_a_refusal_says_why_and_never_holds_the_key(safe):
    with pytest.raises(RuntimeError, match="401.*who are you") as refused:
        safe(key="wrong-key-9876543210").create({"workloadId": "shp-5-b1"})
    assert "wrong-key" not in str(refused.value)
    with pytest.raises(ValueError, match="SHEPHERD_SAFE_API_KEY"):
        safe(key="")
