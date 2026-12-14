import datetime
import importlib.util
import json
import os
import shutil
import signal
import sys
import threading
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
SAFE_SCRIPTS = REPOSITORY / "harness/automations/shepherd/scripts/safe"
DRIVER = SAFE_SCRIPTS / "driver.py"
RUN_ID, ATTEMPT, WORKLOAD_ID = "123456789", "2", "w-1"
NAME = f"shepherd-{RUN_ID}-{ATTEMPT}"
WORKSPACE = "crusoe-hyperloom-dev"
POD = f"{NAME}-master-0"
USER = "0d4e17864e84f0f1d5d9e0dacd67ff6e"
GATEWAY = "global.primus-safe.amd.com"
SSH_COMMAND = f"ssh -o ServerAliveInterval=60 {USER}.{POD}.pytorch.bash.{WORKSPACE}@{GATEWAY} -p 2222"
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
RETURNED = ("result.json", "changes.patch", "log_tail.txt")
TOOL_ENVIRONMENT = {"PATH", "HOME", "LC_ALL"}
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

# The pod's side of the SSH gateway: a fake ssh runs the remote command with bash on this machine, under the
# pod directory the test gives the driver, and can drop a connection before or after it runs the command; a
# fake scp copies the remote path. Each logs what it was given: argv, environment and stdin.
FAKE_SSH = """\
import json, os, subprocess, sys, time
here = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
data = sys.stdin.buffer.read()
command = args[-1]
with open(os.path.join(here, "..", "tools.jsonl"), "a") as log:
    log.write(json.dumps({"tool": "ssh", "argv": args, "env": dict(os.environ), "stdin": data.decode()}) + "\\n")
faults_path = os.path.join(here, "..", "faults.json")
faults = json.load(open(faults_path)) if os.path.exists(faults_path) else {}
mode = None
for marker, modes in faults.items():
    if marker in command and modes:
        mode = modes.pop(0)
        json.dump(faults, open(faults_path, "w"))
        break
if mode == "before":
    sys.stderr.write("kex_exchange_identification: Connection reset by peer\\n")
    sys.exit(255)
if mode == "hang":
    time.sleep(60)
done = subprocess.run(["bash", "-c", command], input=data)
sys.exit(255 if mode == "after" else done.returncode)
"""
FAKE_SCP = """\
import json, os, shutil, sys
here = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
with open(os.path.join(here, "..", "tools.jsonl"), "a") as log:
    log.write(json.dumps({"tool": "scp", "argv": args, "env": dict(os.environ), "stdin": ""}) + "\\n")
shutil.copyfile(args[-2].split(":", 1)[1], args[-1])
"""
FAKE_KEYGEN = """\
import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "..", "tools.jsonl"), "a") as log:
    log.write(json.dumps({"tool": "ssh-keygen", "argv": sys.argv[1:], "env": dict(os.environ), "stdin": ""}) + "\\n")
os.execv(REAL, [REAL] + sys.argv[1:])
"""
# run_in_pod.sh as the test's pod has it: it records what it was given and returns what control/ says.
RUN_IN_POD = """\
#!/usr/bin/env bash
control=CONTROL
echo run >> "$control/runs"
printf '%s\\n%s\\n' "${ANTHROPIC_API_KEY-unset}" "${ANTHROPIC_BASE_URL-unset}" > "$control/received"
pwd > "$control/cwd"
echo "campaign line 1"
uid=$(cat "$control/uid" 2>/dev/null || echo 65534)
[[ $uid == none ]] || echo "$uid" > uid
if [[ -f campaign/spec.json ]]; then dirs=(campaign/out); else
  dirs=(); for spec in campaign/[0-9]/spec.json; do index=${spec#campaign/}; dirs+=("campaign/out/${index%%/*}"); done
fi
[[ -e $control/nofiles ]] && dirs=()
for dir in "${dirs[@]}"; do
  mkdir -p "$dir"
  echo '{"stage": "done"}' > "$dir/result.json"; echo patch > "$dir/changes.patch"; echo tail > "$dir/log_tail.txt"
  echo junk > "$dir/extra.txt"
  if [[ -e $control/link ]]; then rm "$dir/result.json"; ln -s "$control/victim" "$dir/result.json"; fi
done
echo "campaign line 2"
exit "$(cat "$control/exit" 2>/dev/null || echo 0)"
"""


def safe_time(delta):
    return (datetime.datetime.now(datetime.timezone.utc) + delta).strftime("%Y-%m-%dT%H:%M:%S")


def a_workload(phase="Running", ssh_command=SSH_COMMAND, pod_phase="Running", **more):
    pods = [] if pod_phase is None else [{"podId": POD, "phase": pod_phase, "sshCommand": ssh_command}]
    return {"displayName": NAME, "workspaceId": WORKSPACE, "phase": phase, "pods": pods, **more}


class FakeSafe:
    """Primus-SaFE's API, as far as the driver calls it: the workload, and the user's public keys."""

    def __init__(self):
        self.calls = []
        self.workloads = [a_workload()]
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
            self.add_key(payload["description"], payload["publicKey"], safe_time(datetime.timedelta()))
            return 200, b"null"
        if method == "GET" and path == "/api/v1/publickeys":
            limit, offset = int(query.get("limit", ["100"])[0]), int(query.get("offset", ["0"])[0])
            items = self.keys[offset : offset + limit]
            return 200, json.dumps({"totalCount": len(self.keys), "items": items}).encode()
        if method == "DELETE" and path.startswith("/api/v1/publickeys/"):
            key_id = int(path.rsplit("/", 1)[1])
            self.keys = [key for key in self.keys if key["id"] != key_id]
            return 200, b"null"
        return 404, b'{"message": "not found"}'

    def add_key(self, description, public_key, created):
        self.next_id += 1
        key = {"id": self.next_id, "userId": USER, "description": description, "publicKey": public_key}
        self.keys.append({**key, "status": True, "createTime": created, "updateTime": created})
        return self.next_id

    def sent(self, method, marker=""):
        return [call for call in self.calls if call["method"] == method and marker in call["path"]]


@pytest.fixture
def driver():
    spec = importlib.util.spec_from_file_location("safe_driver", DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def safe(driver, monkeypatch):
    fake = FakeSafe()
    monkeypatch.setattr(driver.launcher, "send", fake)
    monkeypatch.setattr(driver, "POLL_SECONDS", 0)
    return fake


@pytest.fixture
def pod(driver, monkeypatch, tmp_path):
    """The pod's directory, the scripts the driver uploads, and the fake tools on PATH."""
    tools = tmp_path / "bin"
    tools.mkdir()
    for name, body in (("ssh", FAKE_SSH), ("scp", FAKE_SCP), ("ssh-keygen", FAKE_KEYGEN)):
        body = body.replace("REAL", repr(shutil.which("ssh-keygen")))
        (tools / name).write_text(f"#!{sys.executable}\n{body}")
        (tools / name).chmod(0o755)
    control = tmp_path / "control"
    control.mkdir()
    (control / "victim").write_text("root's own file\n")
    scripts = tmp_path / "scripts"
    (scripts / "safe").mkdir(parents=True)
    (scripts / "safe/run_in_pod.sh").write_text(RUN_IN_POD.replace("CONTROL", str(control)))
    (scripts / "campaign/__pycache__").mkdir(parents=True)
    (scripts / "campaign/manager.py").write_text("# trusted\n")
    (scripts / "campaign/__pycache__/manager.cpython-312.pyc").write_bytes(b"\0stale")
    monkeypatch.setattr(driver, "SCRIPTS_DIR", scripts)
    monkeypatch.setattr(driver, "POD_DIR", str(tmp_path / "root/shepherd"))
    return tmp_path


def a_config(tmp_path):
    path = tmp_path / "safe-mcp.md"
    path.write_text(f"{FRONTMATTER}\n## Resource configuration\n\n```json\n{json.dumps(RESOURCES)}\n```\n")
    return path


def environment(tmp_path, **more):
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
        **RUNNER_SECRETS,
        **more,
    }
    return {name: value for name, value in environ.items() if value is not None}


def stage(tmp_path, campaigns=1, extra=()):
    """RUNNER_TEMP/campaign as manager.py check leaves it, with whatever else extra names."""
    campaign = tmp_path / "runner/campaign"
    campaign.mkdir(parents=True, exist_ok=True)
    (campaign / "container.env").write_text("MAIN_SHA=0123\nEFFORT=high\n")
    if campaigns == 1:
        (campaign / "spec.json").write_text('{"id": "c1"}\n')
    for index in range(campaigns if campaigns > 1 else 0):
        (campaign / str(index)).mkdir()
        (campaign / str(index) / "spec.json").write_text(json.dumps({"id": f"c{index}"}))
    for name in extra:
        (campaign / name).parent.mkdir(parents=True, exist_ok=True)
        (campaign / name).write_text("stale\n")
    return campaign


def tool_calls(tmp_path, tool=None):
    path = tmp_path / "tools.jsonl"
    calls = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return [call for call in calls if tool is None or call["tool"] == tool]


def run(driver, capsys, tmp_path, command, **env):
    code = driver.main([command, "--config", str(a_config(tmp_path))], environment(tmp_path, **env))
    printed = capsys.readouterr()
    for secret in (SAFE_KEY, USER_KEY, LLM_KEY, *RUNNER_SECRETS.values()):
        assert secret not in printed.out + printed.err
    return code, printed.out, printed.err


def fetched(tmp_path, folder=""):
    out = tmp_path / "runner/campaign/out" / folder
    return sorted(path.name for path in out.iterdir() if path.is_file()) if out.is_dir() else []


def key_ids(safe):
    return sorted(key["id"] for key in safe.keys)


def test_wait_returns_once_the_pod_runs_and_has_an_ssh_command(driver, safe, capsys, tmp_path):
    safe.workloads = [
        a_workload(phase="Pending", pod_phase=None),
        a_workload(phase="Running", pod_phase="Pending", ssh_command=""),
        a_workload(),
    ]
    code, out, err = run(driver, capsys, tmp_path, "wait")
    assert code == 0, err
    assert len(safe.sent("GET", f"/workloads/{WORKLOAD_ID}")) == 3
    assert POD in out and "ready" in out
    assert not safe.sent("POST") and not safe.sent("DELETE")


@pytest.mark.parametrize("phase", ["Failed", "Stopped", "Succeeded", "Evicted"])
def test_wait_fails_when_the_pod_ends_before_it_is_ready(driver, safe, capsys, tmp_path, phase):
    safe.workloads = [a_workload(phase="Pending", pod_phase=None), a_workload(phase=phase, pod_phase=None)]
    code, _, err = run(driver, capsys, tmp_path, "wait")
    assert code == 1 and phase in err


def test_wait_refuses_a_workload_that_is_not_this_attempts_pod(driver, safe, capsys, tmp_path):
    safe.workloads = [a_workload(displayName=f"shepherd-{RUN_ID}-1")]
    code, _, err = run(driver, capsys, tmp_path, "wait")
    assert code == 1 and f"not {NAME}" in err
    assert len(safe.sent("GET")) == 1


def test_wait_rides_out_a_few_failed_reads_but_not_many(driver, safe, capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "MAX_FAILED_READS", 3)
    failures = iter([OSError("reset")] * 2 + [None] * 10)
    safe.answers[("GET", "/workloads/")] = lambda *_: next(failures)
    code, _, err = run(driver, capsys, tmp_path, "wait")
    assert code == 0, err
    failures = iter([(502, {"message": "bad gateway"})] * 10)
    safe.answers[("GET", "/workloads/")] = lambda *_: next(failures)
    code, _, err = run(driver, capsys, tmp_path, "wait")
    assert code == 1 and "502" in err


def test_the_users_injected_key_is_preferred(driver, safe, capsys, tmp_path):
    code, _, err = run(driver, capsys, tmp_path, "wait", USER_APIKEY=USER_KEY)
    assert code == 0, err
    assert {call["auth"] for call in safe.calls} == {f"Bearer {USER_KEY}"}


def test_execute_runs_the_campaign_once_in_the_pod_and_brings_its_outputs_back(
    driver, safe, pod, capsys, tmp_path
):
    stage(tmp_path)
    code, out, err = run(driver, capsys, tmp_path, "execute")
    assert code == 0, err
    shepherd = tmp_path / "root/shepherd"
    # The trusted scripts, without bytecode, and the checked campaign go up; the campaign ran there, once.
    assert (shepherd / "scripts/campaign/manager.py").read_text() == "# trusted\n"
    assert not (shepherd / "scripts/campaign/__pycache__").exists()
    assert sorted(path.name for path in (shepherd / "campaign").iterdir()) == [
        "container.env",
        "out",
        "spec.json",
    ]
    assert (shepherd / "campaign/container.env").read_text() == "MAIN_SHA=0123\nEFFORT=high\n"
    assert (tmp_path / "control/runs").read_text() == "run\n"
    assert (tmp_path / "control/cwd").read_text().strip() == str(shepherd)
    assert (tmp_path / "control/received").read_text() == f"{LLM_KEY}\n{LLM_URL}\n"
    # Nothing the pod prints reaches the job's log: only the uid it ran as and the files it returns come back.
    assert "campaign line" not in out + err
    assert "uid 65534" in out
    assert fetched(tmp_path) == sorted(RETURNED)
    assert json.loads((tmp_path / "runner/campaign/out/result.json").read_text()) == {"stage": "done"}
    # The key it signed in with is SaFE's no more.
    [posted] = safe.sent("POST", "/publickeys")
    assert posted["body"]["description"] == f"aklr-shepherd:{NAME}"
    key_type, _, comment = posted["body"]["publicKey"].split(" ")
    assert (key_type, comment) == ("ssh-ed25519", f"aklr-shepherd:{NAME}")
    assert safe.keys == [] and len(safe.sent("DELETE", "/publickeys/")) == 1


def test_ssh_and_scp_trust_only_the_pinned_gateway_and_get_no_secret(driver, safe, pod, capsys, tmp_path):
    stage(tmp_path)
    code, _, err = run(driver, capsys, tmp_path, "execute", USER_APIKEY=USER_KEY)
    assert code == 0, err
    calls = tool_calls(tmp_path)
    assert {call["tool"] for call in calls} == {"ssh", "scp", "ssh-keygen"}
    secrets = (SAFE_KEY, USER_KEY, LLM_KEY, *RUNNER_SECRETS.values())
    for call in calls:
        assert set(call["env"]) - {"PWD", "SHLVL", "_"} <= TOOL_ENVIRONMENT, call["tool"]
        assert not any(secret in " ".join(call["argv"]) for secret in secrets)
        assert not any(secret in value for secret in secrets for value in call["env"].values())
        if call["tool"] != "ssh-keygen":
            argv = " ".join(call["argv"])
            assert "-F /dev/null" in argv and "StrictHostKeyChecking=yes" in argv
            assert f"UserKnownHostsFile={SAFE_SCRIPTS / 'known_hosts'}" in argv
            assert "GlobalKnownHostsFile=/dev/null" in argv and "IdentityAgent=none" in argv
            assert f"{USER}.{POD}.pytorch.bash.{WORKSPACE}@{GATEWAY}" in argv
    # Only the call that starts the campaign carries the model's key, on its stdin.
    carrying = [call for call in calls if LLM_KEY in call["stdin"]]
    assert len(carrying) == 1 and carrying[0]["tool"] == "ssh"


def test_the_pinned_gateway_key_is_safes_rsa_key():
    text = (SAFE_SCRIPTS / "known_hosts").read_text()
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    assert [line.split()[:2] for line in lines] == [[f"[{GATEWAY}]:2222", "ssh-rsa"]]
    assert "SHA256:B2Q/FSbfxCHf8EySqdPZvOOTqhbZbTHn+slDEBE22Tk" in text


def test_several_campaigns_go_up_and_come_back_by_index(driver, safe, pod, capsys, tmp_path):
    stage(tmp_path, campaigns=2)
    code, _, err = run(driver, capsys, tmp_path, "execute")
    assert code == 0, err
    uploaded = tmp_path / "root/shepherd/campaign"
    assert json.loads((uploaded / "1/spec.json").read_text()) == {"id": "c1"}
    assert fetched(tmp_path, "0") == fetched(tmp_path, "1") == sorted(RETURNED)


@pytest.mark.parametrize(
    ("campaigns", "extra"),
    [
        (1, ("out/result.json",)),
        (1, ("notes.txt",)),
        (1, ("0/spec.json",)),
        (0, ("1/spec.json", "2/spec.json")),
        (2, ("1/notes.txt",)),
    ],
    ids=["old-outputs", "unknown-file", "single-and-indexed", "indexes-with-a-gap", "unknown-in-index"],
)
def test_stale_or_unexpected_runner_files_stop_the_run_before_anything(
    driver, safe, pod, capsys, tmp_path, campaigns, extra
):
    stage(tmp_path, campaigns=campaigns, extra=extra)
    code, _, err = run(driver, capsys, tmp_path, "execute")
    assert code == 2 and "campaign" in err
    assert tool_calls(tmp_path) == [] and safe.calls == []


def test_a_missing_container_env_stops_the_run_before_anything(driver, safe, pod, capsys, tmp_path):
    (stage(tmp_path) / "container.env").unlink()
    code, _, err = run(driver, capsys, tmp_path, "execute")
    assert code == 2 and "container.env" in err
    assert tool_calls(tmp_path) == [] and safe.calls == []


def test_a_failing_campaign_keeps_its_exit_code_and_still_returns_its_outputs(
    driver, safe, pod, capsys, tmp_path
):
    stage(tmp_path)
    (tmp_path / "control/exit").write_text("3")
    code, _, _ = run(driver, capsys, tmp_path, "execute")
    assert code == 3
    assert fetched(tmp_path) == sorted(RETURNED) and safe.keys == []


@pytest.mark.parametrize("uid", ["0", "none"])
def test_a_campaign_that_did_not_run_as_65534_fails_the_step(driver, safe, pod, capsys, tmp_path, uid):
    stage(tmp_path)
    (tmp_path / "control/uid").write_text(uid)
    code, _, err = run(driver, capsys, tmp_path, "execute")
    assert code == 1 and "65534" in err
    assert safe.keys == []


def test_a_campaign_that_succeeded_but_returned_nothing_fails_the_step(driver, safe, pod, capsys, tmp_path):
    stage(tmp_path)
    (tmp_path / "control/nofiles").write_text("")
    code, _, err = run(driver, capsys, tmp_path, "execute")
    assert code == 1 and "returned no file" in err
    assert safe.keys == []


def test_a_returned_file_that_is_a_link_is_not_fetched(driver, safe, pod, capsys, tmp_path):
    stage(tmp_path)
    (tmp_path / "control/link").write_text("")
    code, _, err = run(driver, capsys, tmp_path, "execute")
    assert code == 0, err
    assert fetched(tmp_path) == ["changes.patch", "log_tail.txt"]
    assert all("result.json" not in " ".join(call["argv"]) for call in tool_calls(tmp_path, "scp"))


@pytest.mark.parametrize("marker", ["mkdir launch", "[ -f exit_code ]"], ids=["at-launch", "while-polling"])
def test_a_dropped_connection_reconnects_without_starting_the_campaign_twice(
    driver, safe, pod, capsys, tmp_path, marker
):
    stage(tmp_path)
    (tmp_path / "faults.json").write_text(json.dumps({marker: ["after", "before"]}))
    code, _, err = run(driver, capsys, tmp_path, "execute")
    assert code == 0, err
    assert (tmp_path / "control/runs").read_text() == "run\n"
    assert fetched(tmp_path) == sorted(RETURNED)


@pytest.mark.parametrize(
    "ssh_command",
    [
        f"ssh -o ProxyCommand=evil {USER}.{POD}.pytorch.bash.{WORKSPACE}@{GATEWAY} -p 2222",
        f"ssh -o ServerAliveInterval=60 {USER}.{POD}.pytorch.bash.{WORKSPACE}@evil.example -p 2222",
        f"ssh -o ServerAliveInterval=60 {USER}.{POD}.pytorch.bash.{WORKSPACE}@{GATEWAY} -p 22",
        f"ssh -o ServerAliveInterval=60 {USER}.other-pod.pytorch.bash.{WORKSPACE}@{GATEWAY} -p 2222",
        f"ssh -o ServerAliveInterval=60 {USER}.{POD}.pytorch.bash.other-space@{GATEWAY} -p 2222",
        f"ssh -o ServerAliveInterval=60 {USER}.{POD}.pytorch.sh.{WORKSPACE}@{GATEWAY} -p 2222",
        f"ssh -o ServerAliveInterval=60 {USER}.{POD}.pytorch.bash.{WORKSPACE}@{GATEWAY} -p 2222; id",
    ],
    ids=["option", "host", "port", "pod", "workspace", "shell", "trailer"],
)
def test_an_ssh_command_that_is_not_this_pods_on_the_pinned_gateway_is_refused(
    driver, safe, pod, capsys, tmp_path, ssh_command
):
    stage(tmp_path)
    safe.workloads = [a_workload(ssh_command=ssh_command)]
    code, _, err = run(driver, capsys, tmp_path, "execute")
    assert code == 1 and "sshCommand" in err
    assert tool_calls(tmp_path, "ssh") == [] and not safe.sent("POST")


def test_a_key_safe_kept_although_it_refused_the_post_is_removed(driver, safe, pod, capsys, tmp_path):
    stage(tmp_path)

    def inserted_then_failed(method, path, payload):
        safe.add_key(payload["description"], payload["publicKey"], safe_time(datetime.timedelta()))
        return 500, {"message": "timeout"}

    safe.answers[("POST", "/publickeys")] = inserted_then_failed
    code, _, err = run(driver, capsys, tmp_path, "execute")
    assert code == 1 and "500" in err
    assert safe.keys == [] and tool_calls(tmp_path, "ssh") == []


def test_only_the_exact_key_this_execute_posted_is_removed(driver, safe, pod, capsys, tmp_path):
    stage(tmp_path)
    old = safe_time(-datetime.timedelta(hours=9))
    marker = f"aklr-shepherd:{NAME}"
    twin = safe.add_key(marker, f"ssh-ed25519 AAAAother {marker}", old)
    other_attempt = safe.add_key(
        "aklr-shepherd:shepherd-1-1", "ssh-ed25519 AAAAx aklr-shepherd:shepherd-1-1", old
    )
    personal = safe.add_key("laptop", "ssh-ed25519 AAAAlaptop me@laptop", "2020-01-01T00:00:00")
    code, _, err = run(driver, capsys, tmp_path, "execute")
    assert code == 0, err
    assert key_ids(safe) == [twin, other_attempt, personal]


def test_revoke_removes_only_keys_bound_to_the_provision_attempt_by_description_and_comment(
    driver, safe, capsys, tmp_path
):
    now = safe_time(datetime.timedelta())
    marker = f"aklr-shepherd:{NAME}"
    mine = safe.add_key(marker, f"ssh-ed25519 AAAAmine {marker}", now)
    other_comment = safe.add_key(marker, "ssh-ed25519 AAAAx me@laptop", now)
    other_description = safe.add_key("laptop", f"ssh-ed25519 AAAAy {marker}", now)
    other_type = safe.add_key(marker, f"ssh-rsa AAAAz {marker}", now)
    longer = safe.add_key(f"{marker}0", f"ssh-ed25519 AAAAw {marker}0", now)
    other_attempt = safe.add_key(
        "aklr-shepherd:shepherd-1-1", "ssh-ed25519 AAAAv aklr-shepherd:shepherd-1-1", "2020-01-01T00:00:00"
    )
    # Cleanup's own attempt may be later than the pod's: the attempt it revokes for is provision's.
    code, out, err = run(
        driver, capsys, tmp_path, "revoke", GITHUB_RUN_ATTEMPT="3", PROVISION_ATTEMPT=ATTEMPT
    )
    assert code == 0, err
    assert key_ids(safe) == [other_comment, other_description, other_type, longer, other_attempt]
    assert json.loads(out)["revoked"] == [mine]


def test_revoke_needs_the_provision_attempt(driver, safe, capsys, tmp_path):
    code, _, err = run(driver, capsys, tmp_path, "revoke")
    assert code == 2 and "PROVISION_ATTEMPT" in err
    assert safe.calls == []


def test_a_cancelled_execute_still_removes_its_key(driver, safe, pod, capsys, tmp_path):
    stage(tmp_path)
    (tmp_path / "faults.json").write_text(json.dumps({"[ -f exit_code ]": ["hang"]}))
    previous = signal.getsignal(signal.SIGTERM)
    timer = threading.Timer(2.0, os.kill, (os.getpid(), signal.SIGTERM))
    timer.start()
    try:
        code, _, err = run(driver, capsys, tmp_path, "execute")
    finally:
        timer.cancel()
    assert code == 128 + signal.SIGTERM and "SIGTERM" in err
    assert safe.keys == [] and len(safe.sent("DELETE", "/publickeys/")) == 1
    assert signal.getsignal(signal.SIGTERM) == previous


def test_a_key_that_cannot_be_removed_fails_the_step(driver, safe, pod, capsys, tmp_path):
    stage(tmp_path)
    safe.answers[("DELETE", "/publickeys/")] = (500, {"message": "db down"})
    code, _, err = run(driver, capsys, tmp_path, "execute")
    assert code == 1 and "could not remove" in err


@pytest.mark.parametrize(
    "env",
    [
        {"WORKLOAD_ID": "../w"},
        {"GITHUB_RUN_ATTEMPT": "0"},
        {"ANTHROPIC_API_KEY": None},
        {"ANTHROPIC_API_KEY": "two\nlines"},
        {"ANTHROPIC_BASE_URL": ""},
        {"RUNNER_TEMP": None},
    ],
    ids=["workload", "attempt", "no-model-key", "newline", "no-model-url", "no-runner-temp"],
)
def test_execute_with_a_wrong_environment_does_nothing(driver, safe, pod, capsys, tmp_path, env):
    stage(tmp_path)
    code, _, _ = run(driver, capsys, tmp_path, "execute", **env)
    assert code == 2
    assert safe.calls == [] and tool_calls(tmp_path) == []
