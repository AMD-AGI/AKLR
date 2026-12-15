import datetime
import importlib.util
import json
from pathlib import Path

import pytest
from fake_safe import (
    ATTEMPT,
    GATEWAY,
    KNOWN_HOSTS,
    NAME,
    POD,
    RUN_ID,
    SECRETS,
    USER,
    USER_KEY,
    WORKLOAD_ID,
    WORKSPACE,
    FakeSafeApi,
    format_safe_timestamp,
    make_runner_environment,
    make_safe_config,
    make_workload,
)

SAFE_SCRIPTS = Path(__file__).resolve().parents[3] / "harness/automations/shepherd/scripts/safe"
PENDING_TIMEOUT_MESSAGE = "the workload has been pending longer than its pending timeout"


def stopped_workload(
    condition_type="AdminStopped", status="True", message=PENDING_TIMEOUT_MESSAGE, reason=None, start_time=""
):
    condition = {"type": condition_type, "status": status, "message": message}
    if reason is not None:
        condition["reason"] = reason
    return make_workload(phase="Stopped", pod_phase=None, startTime=start_time, conditions=[condition])


@pytest.fixture
def ssh():
    spec = importlib.util.spec_from_file_location("safe_ssh", SAFE_SCRIPTS / "ssh.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def safe(ssh, monkeypatch):
    fake = FakeSafeApi()
    monkeypatch.setattr(ssh.workload, "send_http_request", fake)
    monkeypatch.setattr(ssh, "POD_POLL_INTERVAL_SECONDS", 0)
    return fake


def run(ssh, capsys, tmp_path, command, **env):
    code = ssh.main(
        [command, "--config", str(make_safe_config(tmp_path))], make_runner_environment(tmp_path, **env)
    )
    printed = capsys.readouterr()
    assert not any(secret in printed.out + printed.err for secret in SECRETS)
    return code, printed.out, printed.err


def key_ids(safe):
    return sorted(key["id"] for key in safe.keys)


def test_wait_returns_when_pod_accepts_ssh(ssh, safe, capsys, tmp_path):
    safe.workloads = [
        make_workload(phase="Pending", pod_phase=None),
        make_workload(phase="Running", pod_phase="Pending", ssh_command=""),
        make_workload(),
    ]
    code, out, err = run(ssh, capsys, tmp_path, "wait")
    assert code == 0, err
    assert len(safe.sent("GET", f"/workloads/{WORKLOAD_ID}")) == 3
    assert POD in out and "ready" in out
    assert not safe.sent("POST") and not safe.sent("DELETE")


@pytest.mark.parametrize("phase", ["Failed", "Stopped", "Succeeded", "Evicted"])
def test_wait_fails_when_pod_ends_early(ssh, safe, capsys, tmp_path, phase):
    safe.workloads = [
        make_workload(phase="Pending", pod_phase=None),
        make_workload(phase=phase, pod_phase=None),
    ]
    code, _, err = run(ssh, capsys, tmp_path, "wait")
    assert code == 1 and phase in err and "pending timeout" not in err


@pytest.mark.parametrize("reason", ["run_0_times", "run_1_times", None])
def test_wait_reports_safe_pending_timeout(ssh, safe, capsys, tmp_path, reason):
    safe.workloads = [make_workload(phase="Pending", pod_phase=None), stopped_workload(reason=reason)]
    code, _, err = run(ssh, capsys, tmp_path, "wait")
    assert code == 1
    assert f"{NAME} waited in SaFE's queue longer than its pending timeout of 21600 seconds" in err
    assert len(safe.sent("GET", f"/workloads/{WORKLOAD_ID}")) == 2


@pytest.mark.parametrize(
    "condition",
    [
        {"message": "the workload has timed out"},
        {"status": "False"},
        {"condition_type": "Pending"},
        {"message": f"{PENDING_TIMEOUT_MESSAGE} SECRET-TAIL"},
        {"start_time": "2026-12-15T08:00:00"},
    ],
    ids=["runtime-timeout", "not-true", "other-type", "other-message", "started"],
)
def test_wait_reports_other_stops_as_stopped(ssh, safe, capsys, tmp_path, condition):
    safe.workloads = [stopped_workload(**condition)]
    code, _, err = run(ssh, capsys, tmp_path, "wait")
    assert code == 1 and "Stopped" in err
    assert "pending timeout" not in err and "SECRET-TAIL" not in err and "timed out" not in err


@pytest.mark.parametrize("answer", [None, (503, {"message": "busy"})], ids=["pending", "unavailable"])
def test_wait_gives_up_after_365_minutes(ssh, safe, capsys, tmp_path, monkeypatch, answer):
    clock = iter(range(0, 10**6, 60 * 60))
    monkeypatch.setattr(ssh.time, "monotonic", lambda: next(clock))
    safe.workloads = [make_workload(phase="Pending", pod_phase=None)]
    safe.answers[("GET", "/workloads/")] = answer
    code, _, err = run(ssh, capsys, tmp_path, "wait")
    assert code == 1 and f"{NAME} did not run with SSH within 365 minutes" in err
    assert len(safe.sent("GET", f"/workloads/{WORKLOAD_ID}")) == 6


def test_wait_rejects_other_attempt_workload(ssh, safe, capsys, tmp_path):
    safe.workloads = [make_workload(displayName=f"shepherd-{RUN_ID}-1")]
    code, _, err = run(ssh, capsys, tmp_path, "wait")
    assert code == 1 and f"not {NAME}" in err
    assert len(safe.sent("GET")) == 1


def test_wait_retries_transient_errors_up_to_limit(ssh, safe, capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(ssh, "MAX_RETRY_ATTEMPTS", 3)
    failures = iter([OSError("reset"), (503, {"message": "busy"})] + [None] * 10)
    safe.answers[("GET", "/workloads/")] = lambda *_: next(failures)
    code, _, err = run(ssh, capsys, tmp_path, "wait")
    assert code == 0, err
    safe.calls.clear()
    safe.answers[("GET", "/workloads/")] = (502, {"message": "bad gateway"})
    code, _, err = run(ssh, capsys, tmp_path, "wait")
    assert code == 1 and "502" in err and len(safe.calls) == 3


def test_wait_stops_on_refusal(ssh, safe, capsys, tmp_path):
    safe.answers[("GET", "/workloads/")] = (403, {"message": "forbidden"})
    code, _, err = run(ssh, capsys, tmp_path, "wait")
    assert code == 1 and "403" in err and len(safe.calls) == 1


def test_injected_user_key_is_preferred(ssh, safe, capsys, tmp_path):
    code, _, err = run(ssh, capsys, tmp_path, "wait", USER_APIKEY=USER_KEY)
    assert code == 0, err
    assert {call["auth"] for call in safe.calls} == {f"Bearer {USER_KEY}"}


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
def test_unexpected_ssh_command_is_rejected(ssh, safe, capsys, tmp_path, ssh_command):
    safe.workloads = [make_workload(ssh_command=ssh_command)]
    code, _, err = run(ssh, capsys, tmp_path, "wait")
    assert code == 1 and "sshCommand" in err


def test_no_gateway_key_is_kept_in_the_repository():
    assert not (SAFE_SCRIPTS / "known_hosts").exists()


@pytest.mark.parametrize("known_hosts", [None, "", " \n\n"], ids=["missing", "empty", "blank"])
def test_wait_without_known_hosts_does_nothing(ssh, safe, capsys, tmp_path, known_hosts):
    code, _, err = run(ssh, capsys, tmp_path, "wait", SHEPHERD_SAFE_KNOWN_HOSTS=known_hosts)
    assert code == 2 and "SHEPHERD_SAFE_KNOWN_HOSTS" in err
    assert safe.calls == []


@pytest.mark.parametrize(
    "known_hosts",
    [
        KNOWN_HOSTS.replace(":2222", ":2223"),
        KNOWN_HOSTS.replace(GATEWAY, "other.primus-safe.amd.com"),
        KNOWN_HOSTS.replace(f"[{GATEWAY}]", f"@revoked [{GATEWAY}]"),
    ],
    ids=["port", "host", "revoked"],
)
def test_wait_rejects_known_hosts_without_the_gateway(ssh, safe, capsys, tmp_path, known_hosts):
    code, _, err = run(ssh, capsys, tmp_path, "wait", SHEPHERD_SAFE_KNOWN_HOSTS=known_hosts)
    assert code == 1 and "known_hosts pins no key" in err


def test_revoke_removes_only_provision_attempt_keys(ssh, safe, capsys, tmp_path):
    now = format_safe_timestamp(datetime.timedelta())
    marker = f"aklr-shepherd:{NAME}"
    mine = safe.add_key(marker, f"ssh-ed25519 AAAAmine {marker}", now)
    other_comment = safe.add_key(marker, "ssh-ed25519 AAAAx me@laptop", now)
    other_description = safe.add_key("laptop", f"ssh-ed25519 AAAAy {marker}", now)
    other_type = safe.add_key(marker, f"ssh-rsa AAAAz {marker}", now)
    longer = safe.add_key(f"{marker}0", f"ssh-ed25519 AAAAw {marker}0", now)
    other_attempt = safe.add_key(
        "aklr-shepherd:shepherd-1-1", "ssh-ed25519 AAAAv aklr-shepherd:shepherd-1-1", "2020-01-01T00:00:00"
    )
    code, out, err = run(ssh, capsys, tmp_path, "revoke", GITHUB_RUN_ATTEMPT="3", PROVISION_ATTEMPT=ATTEMPT)
    assert code == 0, err
    assert key_ids(safe) == [other_comment, other_description, other_type, longer, other_attempt]
    assert json.loads(out)["revoked"] == [mine]


def test_revoke_requires_provision_attempt(ssh, safe, capsys, tmp_path):
    code, _, err = run(ssh, capsys, tmp_path, "revoke")
    assert code == 2 and "PROVISION_ATTEMPT" in err
    assert safe.calls == []
