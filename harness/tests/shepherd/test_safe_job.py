"""Exercise SaFE jobs through the CLI, against a fake SaFE API on this host."""

import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "automations/shepherd/skills/optimize-and-deliver-kernels/scripts/safe_job.py"
)
KEY = "safe-key-0123456789"


class FakeSafe(BaseHTTPRequestHandler):
    """Workloads by ID; `logs` holds each one's pod log."""

    workloads, logs, calls = {}, {}, []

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
        self.calls.append((method, self.path, self.headers.get("Authorization"), body))
        if self.headers.get("Authorization") != f"Bearer {KEY}":
            return self.answer(401, {"errorCode": "Primus.00401"})
        name = self.path.removeprefix("/api/v1/workloads").strip("/").split("/")[0]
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
            return self.answer(200, {"logs": self.logs.get(name, [])})
        running = name in self.logs
        pods = [{"podId": f"{name}-pod", "phase": "Running", "hostIP": "10.0.0.1"}] if running else []
        return self.answer(200, {"phase": "Running" if running else "Pending", "message": "", "pods": pods})

    def do_GET(self):
        self.handle_one("GET")

    def do_POST(self):
        self.handle_one("POST")

    def do_DELETE(self):
        self.handle_one("DELETE")


@pytest.fixture
def safe(tmp_path):
    FakeSafe.workloads, FakeSafe.logs, FakeSafe.calls = {}, {}, []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeSafe)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    (tmp_path / "safe.key").write_text(KEY + "\n")
    (tmp_path / "safe.key").chmod(0o600)
    (tmp_path / "config.yaml").write_text(
        json.dumps(
            {
                "execution": {
                    "image": "registry/image@sha256:abc",
                    "safe": {
                        "url": f"http://127.0.0.1:{server.server_port}",
                        "workspace": "ws",
                        "key_file": str(tmp_path / "safe.key"),
                        "resources": {"gpu": "8", "cpu": "96", "memory": "512Gi"},
                    },
                }
            }
        )
    )

    def run(*command, code=0):
        result = subprocess.run(
            [sys.executable, "-I", str(SCRIPT), *command, "--config", "config.yaml"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert result.returncode == code, result.stderr
        assert KEY not in result.stdout + result.stderr
        return result.stdout

    yield run
    server.shutdown()


def pod_log(tmp_path, script, files=None, minutes="1"):
    """What the pod prints for `script`: the same code the workload's entry point runs."""
    inputs = io.BytesIO()
    with tarfile.open(fileobj=inputs, mode="w:gz") as archive:
        for name, text in (files or {}).items():
            member = tarfile.TarInfo(name)
            member.size = len(text)
            archive.addfile(member, io.BytesIO(text.encode()))
    result = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "pod", "--exit"],
        cwd=tmp_path,
        env={
            **os.environ,
            "SHEPHERD_SCRIPT": base64.b64encode(script.encode()).decode(),
            "SHEPHERD_INPUT": base64.b64encode(inputs.getvalue()).decode(),
            "TIMEOUT_MINUTES": minutes,
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines()


def submit(safe, tmp_path, *more, code=0):
    (tmp_path / "step.sh").write_text("echo hi\n")
    return safe(
        "submit", "--name", "c1-worker", "--script", "step.sh", "--timeout-minutes", "90", *more, code=code
    )


def test_submit_posts_one_deployment_with_the_policys_resources(safe, tmp_path):
    (tmp_path / "model.env").write_text(
        "ANTHROPIC_API_KEY=model-secret\n# comment\nANTHROPIC_BASE_URL=https://g\n"
    )
    (tmp_path / "input").mkdir()
    (tmp_path / "input/kernel.py").write_text("K = 1\n")
    out = submit(
        safe, tmp_path, "--env", "HIP_VISIBLE_DEVICES=0", "--env-file", "model.env", "--input", "input"
    )
    assert json.loads(out) == {"name": "c1-worker"}
    payload = FakeSafe.workloads["c1-worker"]
    assert payload["workspaceId"] == "ws"
    assert payload["groupVersionKind"] == {"kind": "Deployment", "version": "v1"}
    # As a PR's GPU CI: below the runs of main, which take the published measurements.
    assert payload["priority"] == 1
    assert payload["images"] == ["registry/image@sha256:abc"]
    assert payload["resources"] == [{"replica": 1, "gpu": "8", "cpu": "96", "memory": "512Gi"}]
    # SaFE's own limit covers the wait for a node too; the pod limits the step itself.
    assert payload["timeout"] > 90 * 60
    env = payload["env"]
    assert env["TIMEOUT_MINUTES"] == "90"
    assert env["HIP_VISIBLE_DEVICES"] == "0"
    assert env["ANTHROPIC_API_KEY"] == "model-secret" and env["ANTHROPIC_BASE_URL"] == "https://g"
    assert base64.b64decode(env["SHEPHERD_SCRIPT"]) == b"echo hi\n"
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(env["SHEPHERD_INPUT"]))) as archive:
        assert archive.getnames() == ["kernel.py"]
    # The entry point is this script's pod side, carried in the workload itself.
    assert b" pod" in base64.b64decode(payload["entryPoints"][0])


@pytest.mark.parametrize("name", ["C1", "a_b", "-a", "a" * 41, "a/b"])
def test_submit_refuses_a_name_safe_would_change(safe, tmp_path, name):
    (tmp_path / "step.sh").write_text("true\n")
    safe("submit", "--name", name, "--script", "step.sh", "--timeout-minutes", "5", code=2)
    assert not FakeSafe.workloads


def test_submit_refuses_an_existing_name_and_a_linked_input(safe, tmp_path):
    submit(safe, tmp_path)
    posts = len([call for call in FakeSafe.calls if call[0] == "POST"])
    submit(safe, tmp_path, code=2)
    assert len([call for call in FakeSafe.calls if call[0] == "POST"]) == posts
    (tmp_path / "input").mkdir()
    (tmp_path / "input/link").symlink_to("/etc/passwd")
    safe(
        "submit", "--name", "c2-worker", "--script", "step.sh", "--timeout-minutes", "5", "--input", "input", code=2
    )  # fmt: skip
    assert "c2-worker" not in FakeSafe.workloads


def test_status_tells_absent_pending_running_and_done(safe, tmp_path):
    assert json.loads(safe("status", "--name", "c1-worker")) == {"name": "c1-worker", "phase": "absent"}
    submit(safe, tmp_path)
    assert json.loads(safe("status", "--name", "c1-worker"))["phase"] == "Pending"
    log = pod_log(tmp_path, "echo one; echo two; exit 3")
    FakeSafe.logs["c1-worker"] = log[:2]
    status = json.loads(safe("status", "--name", "c1-worker"))
    assert status["phase"] == "Running" and "exit_code" not in status
    FakeSafe.logs["c1-worker"] = log
    status = json.loads(safe("status", "--name", "c1-worker"))
    assert status["exit_code"] == 3
    assert [line for line in status["output"] if line in ("one", "two")] == ["one", "two"]


def test_collect_unpacks_what_the_step_left_in_its_output_directory(safe, tmp_path):
    submit(safe, tmp_path)
    FakeSafe.logs["c1-worker"] = pod_log(
        tmp_path,
        'cat "$INPUT/kernel.py" > "$OUTPUT/copy.py"; mkdir "$OUTPUT/d"; echo r > "$OUTPUT/d/report.md"',
        {"kernel.py": "K = 1\n"},
    )
    out = json.loads(safe("collect", "--name", "c1-worker", "--output", "got"))
    assert out["exit_code"] == 0
    assert (tmp_path / "got/copy.py").read_text() == "K = 1\n"
    assert (tmp_path / "got/d/report.md").read_text() == "r\n"
    chunks = [line.split()[1] for line in FakeSafe.logs["c1-worker"] if line.startswith("SHEPHERD_DATA ")]
    assert out["sha256"] == hashlib.sha256(b"".join(map(base64.b64decode, chunks))).hexdigest()


def test_collect_refuses_links_a_broken_archive_and_an_unfinished_step(safe, tmp_path):
    submit(safe, tmp_path)
    log = pod_log(tmp_path, 'ln -s /etc/passwd "$OUTPUT/link"; echo ok > "$OUTPUT/file"')
    FakeSafe.logs["c1-worker"] = log
    safe("collect", "--name", "c1-worker", "--output", "got", code=2)
    assert not (tmp_path / "got").exists()
    FakeSafe.logs["c1-worker"] = pod_log(tmp_path, 'echo ok > "$OUTPUT/file"')
    data = [n for n, line in enumerate(FakeSafe.logs["c1-worker"]) if line.startswith("SHEPHERD_DATA ")]
    FakeSafe.logs["c1-worker"][data[0]] = "SHEPHERD_DATA " + base64.b64encode(b"tampered").decode()
    safe("collect", "--name", "c1-worker", "--output", "got", code=2)
    FakeSafe.logs["c1-worker"] = log[:1]
    safe("collect", "--name", "c1-worker", "--output", "got", code=2)
    assert not (tmp_path / "got").exists()


def test_delete_is_confirmed_only_when_the_workload_is_observed_gone(safe, tmp_path):
    submit(safe, tmp_path)
    assert json.loads(safe("delete", "--name", "c1-worker")) == {"name": "c1-worker", "phase": "absent"}
    assert "c1-worker" not in FakeSafe.workloads
    # Deleting what is not there is the same observation.
    assert json.loads(safe("delete", "--name", "c1-worker"))["phase"] == "absent"


def test_a_missing_or_open_key_file_is_refused(safe, tmp_path):
    (tmp_path / "safe.key").chmod(0o644)
    safe("status", "--name", "c1-worker", code=2)
    (tmp_path / "safe.key").unlink()
    safe("status", "--name", "c1-worker", code=2)


def test_the_pod_stops_a_step_at_its_limit(tmp_path):
    done = [
        line for line in pod_log(tmp_path, "sleep 30", minutes="0.02") if line.startswith("SHEPHERD_DONE ")
    ]
    assert done and done[0].split()[1] == "124"


def test_the_committed_policy_names_what_a_submit_reads():
    import yaml

    policy = yaml.safe_load((SCRIPT.parents[3] / "policy.yaml").read_text())
    safe = policy["execution"]["safe"]
    assert safe["url"].startswith("https://") and safe["workspace"] and safe["key_file"]
    assert {"gpu", "cpu", "memory", "sharedMemory", "ephemeralStorage"} <= set(safe["resources"])
    assert all(isinstance(value, str) for value in safe["resources"].values())
    assert all(url.startswith("https://") for url in safe["ca_urls"])
    assert not {"cluster", "gpus"} & set(policy["execution"])
