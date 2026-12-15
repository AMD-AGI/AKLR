import datetime
import json
import os
from urllib.parse import parse_qs, urlsplit

RUN_ID, ATTEMPT, WORKLOAD_ID = "123456789", "2", "w-1"
NAME = f"shepherd-{RUN_ID}-{ATTEMPT}"
WORKSPACE = "crusoe-hyperloom-dev"
POD = f"{NAME}-master-0"
USER = "0d4e17864e84f0f1d5d9e0dacd67ff6e"
GATEWAY = "global.primus-safe.amd.com"
SSH_COMMAND = f"ssh -o ServerAliveInterval=60 {USER}.{POD}.pytorch.bash.{WORKSPACE}@{GATEWAY} -p 2222"
KNOWN_HOSTS = (
    "mirror.example ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFakeMirrorKeyForTestsOnly\n"
    f"[{GATEWAY}]:2222 ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABAQFakeGatewayKeyForTestsOnly\n"
)
SAFE_KEY, USER_KEY = "safe-key-from-the-secret", "user-key-safe-injected"
LLM_KEY, LLM_URL = "sk-llm-key-must-stay-in-stdin", "https://llm.example/v1"
RUNNER_SECRETS = {
    "GH_TOKEN": "ghs_runner_token",
    "GITHUB_TOKEN": "ghs_other_token",
    "ACTIONS_RUNTIME_TOKEN": "actions-runtime-token",
    "ACTIONS_ID_TOKEN_REQUEST_TOKEN": "oidc-token",
    "SSH_AUTH_SOCK": "/tmp/agent.sock",
    "LD_PRELOAD": "/tmp/evil.so",
}
SECRETS = (SAFE_KEY, USER_KEY, LLM_KEY, *RUNNER_SECRETS.values())
FRONTMATTER = """---
mcp-servers:
  primus-safe:
    type: http
    url: https://global.primus-safe.amd.com/api/v1/safe-mcp/mcp
---
"""
SIZES = {
    "cpu": 12,
    "memory_gi": 64,
    "shared_memory_gi": 16,
    "ephemeral_storage_gi": 36,
    "timeout_minutes": 360,
}
RESOURCES = {
    "max_concurrent": 32,
    "allowed_workspaces": [WORKSPACE, "crusoe-primus-turbo-dev"],
    "defaults": SIZES,
    "limits": {name: {"min": 1, "max": 1000} for name in SIZES},
}


def format_safe_timestamp(delta):
    return (datetime.datetime.now(datetime.timezone.utc) + delta).strftime("%Y-%m-%dT%H:%M:%S")


def make_workload(phase="Running", ssh_command=SSH_COMMAND, pod_phase="Running", **more):
    pods = [] if pod_phase is None else [{"podId": POD, "phase": pod_phase, "sshCommand": ssh_command}]
    return {"displayName": NAME, "workspaceId": WORKSPACE, "phase": phase, "pods": pods, **more}


class FakeSafeApi:
    def __init__(self):
        self.calls = []
        self.workloads = [make_workload()]
        self.keys = []
        self.next_id = 41
        self.answers = {}

    def __call__(self, method, url, headers, body, opener=None):
        parts = urlsplit(url)
        path, query = parts.path, parse_qs(parts.query)
        payload = json.loads(body) if body else None
        self.calls.append(
            {"method": method, "path": path, "auth": headers.get("Authorization"), "body": payload}
        )
        for (answer_method, marker), answer in self.answers.items():
            if answer_method == method and marker in path:
                if callable(answer):
                    answer = answer(method, path, payload)
                if isinstance(answer, Exception):
                    raise answer
                if answer is not None:
                    status, value = answer
                    return status, value if isinstance(value, bytes) else json.dumps(value).encode()
        if method == "GET" and path == f"/api/v1/workloads/{WORKLOAD_ID}":
            workload = self.workloads.pop(0) if len(self.workloads) > 1 else self.workloads[0]
            return 200, json.dumps(workload).encode()
        if method == "POST" and path == "/api/v1/publickeys":
            self.add_key(
                payload["description"], payload["publicKey"], format_safe_timestamp(datetime.timedelta())
            )
            return 200, b"null"
        if method == "GET" and path == "/api/v1/publickeys":
            limit, offset = int(query.get("limit", ["100"])[0]), int(query.get("offset", ["0"])[0])
            items = self.keys[offset : offset + limit]
            return 200, json.dumps({"totalCount": len(self.keys), "items": items}).encode()
        if method == "DELETE" and path.startswith("/api/v1/publickeys/"):
            key_id = int(path.rsplit("/", 1)[1])
            self.keys = [key for key in self.keys if key["id"] != key_id]
            return 200, b"null"
        return 404, b'{"message": "not found", "errorCode": "Primus.00004"}'

    def add_key(self, description, public_key, created):
        self.next_id += 1
        key = {"id": self.next_id, "userId": USER, "description": description, "publicKey": public_key}
        self.keys.append({**key, "status": True, "createTime": created, "updateTime": created})
        return self.next_id

    def sent(self, method, marker=""):
        return [call for call in self.calls if call["method"] == method and marker in call["path"]]


def make_safe_config(tmp_path):
    path = tmp_path / "safe-mcp.md"
    path.write_text(f"{FRONTMATTER}\n## Resource configuration\n\n```json\n{json.dumps(RESOURCES)}\n```\n")
    return path


def make_runner_environment(tmp_path, **more):
    environ = {
        "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
        "HOME": str(tmp_path / "runner-home"),
        "RUNNER_TEMP": str(tmp_path / "runner"),
        "GITHUB_RUN_ID": RUN_ID,
        "GITHUB_RUN_ATTEMPT": ATTEMPT,
        "WORKLOAD_ID": WORKLOAD_ID,
        "SAFE_API_KEY": SAFE_KEY,
        "ANTHROPIC_API_KEY": LLM_KEY,
        "ANTHROPIC_BASE_URL": LLM_URL,
        "SHEPHERD_SAFE_KNOWN_HOSTS": KNOWN_HOSTS,
        **RUNNER_SECRETS,
        **more,
    }
    return {name: value for name, value in environ.items() if value is not None}
