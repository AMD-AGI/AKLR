import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "automations/shepherd"
sys.path.insert(0, str(ROOT / "scripts"))
from campaign import execute
from safe import ssh

NOW = 1_800_000_000
FULL_WAIT = ssh.POD_WAIT_SECONDS - ssh.POD_POLL_INTERVAL_SECONDS


@pytest.mark.parametrize(
    ("deadline_minutes", "last_read"),
    [(None, FULL_WAIT), (10, 570), (0, None), (10_000, FULL_WAIT)],
)
def test_the_wait_stops_when_the_deadline_no_longer_leaves_the_shortest_pod(
    monkeypatch, deadline_minutes, last_read
):
    clock, reads = [0], []
    payload = {"targets": [{}, {}]}
    if deadline_minutes is not None:
        deadline = NOW + (305 + deadline_minutes) * 60
        payload["deadline"] = ssh.time.strftime("%Y-%m-%dT%H:%M:%SZ", ssh.time.gmtime(deadline))
    monkeypatch.setattr(ssh, "fetch_safe_user_id", lambda api_client: "user-1")
    monkeypatch.setattr(ssh.client, "SafeClient", lambda config, environ: None)
    monkeypatch.setattr(
        ssh.workload, "fetch_verified_workload", lambda *args: reads.append(clock[0]) or {"phase": "Pending"}
    )
    monkeypatch.setattr(ssh.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    monkeypatch.setattr(ssh.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(ssh.time, "time", lambda: NOW + clock[0])
    environ = {
        "GITHUB_REPOSITORY_ID": "1",
        "GITHUB_RUN_ID": "77",
        "GITHUB_RUN_ATTEMPT": "2",
        "WORKLOAD_ID": "shepherd-1-77-2",
        "WORKSPACE": "crusoe-hyperloom-dev",
        "SHEPHERD_SAFE_KNOWN_HOSTS": "global.primus-safe.amd.com ssh-rsa AAAA",
        "REQUEST_DEADLINE": payload.get("deadline"),
        "MINIMUM_MINUTES": "305",
    }

    assert ssh.main(["wait", "--config", str(ROOT / "workflows/shared/safe-mcp.md")], environ) == 1
    assert (reads[-1] if reads else None) == last_read


@pytest.fixture
def pod(monkeypatch, tmp_path):
    monkeypatch.setattr(ssh.time, "sleep", lambda _: None)
    monkeypatch.setattr(ssh.client, "REDACTED_VALUES", set())
    return ssh.PodSshClient(("runner", "safe", "2222"), tmp_path / "key", tmp_path / "hosts", {})


def gateway(monkeypatch, *responses):
    replies = iter(responses)

    def run(argv, **kwargs):
        assert argv[0] == "ssh"
        return subprocess.CompletedProcess(argv, *next(replies))

    monkeypatch.setattr(subprocess, "run", run)


@pytest.mark.parametrize(
    "stdout,stderr",
    [(b"", b"exec forwarding refused"), (b"", b""), (b"connection interrupted\n", b"")],
)
def test_poll_recovers_after_gateway_rollover(pod, monkeypatch, capsys, stdout, stderr):
    gateway(monkeypatch, (1, stdout, stderr), (0, b"running\n0\n2\n", b""), (0, b"ended 0\n", b""))
    kept = []
    assert execute.wait_for_campaign(pod, kept.append) == 0
    assert kept == [{0, 2}]
    log = capsys.readouterr().err
    assert "reading the campaign" in log and "ssh exited 1" in log
    assert (stderr or stdout).decode().strip() in log


@pytest.mark.parametrize("code", range(90, 97))
def test_explicit_pod_failures_are_final(pod, monkeypatch, code):
    gateway(monkeypatch, (code, b"", b"pod script failed"))
    with pytest.raises(ssh.client.SafeRequestError, match=f"exited {code}.*pod script failed"):
        execute.wait_for_campaign(pod, None)


def test_a_command_with_side_effects_is_not_retried_on_exit_1(pod, monkeypatch):
    gateway(monkeypatch, (1, b"garbage\n", b""))
    with pytest.raises(ssh.client.SafeRequestError, match="exited 1"):
        pod.run_ssh_command("start", b"secrets\n")


def test_a_running_poll_hands_over_each_snapshot_it_lists(pod, monkeypatch):
    gateway(monkeypatch, (0, b"running\n", b""), (0, b"running\n0\n2\n", b""), (0, b"ended 1\n", b""))
    kept = []
    assert execute.wait_for_campaign(pod, kept.append) == 1
    assert kept == [set(), {0, 2}]


@pytest.mark.parametrize("code", [1, 255])
@pytest.mark.parametrize(
    "message", [b"Permission denied", b"Host key verification failed", b"permission denied"]
)
def test_poll_never_retries_authentication_failures(pod, monkeypatch, code, message):
    gateway(monkeypatch, (code, b"", message + b"." * 350))
    with pytest.raises(ssh.client.SafeRequestError, match=message.decode()):
        execute.wait_for_campaign(pod, None)


def test_a_pod_reply_is_not_a_gateway_refusal(pod, monkeypatch):
    gateway(monkeypatch, (1, b"running\n", b""))
    with pytest.raises(ssh.client.SafeRequestError, match="exited 1.*running"):
        execute.wait_for_campaign(pod, None)


@pytest.mark.parametrize("code,stderr", [(1, True), (1, False), (255, True)])
def test_gateway_errors_are_redacted_before_truncation(pod, monkeypatch, capsys, code, stderr):
    env = {"ANTHROPIC_API_KEY": "model-secret", "SAFE_API_KEY": "safe-secret"}
    ssh.client.SafeClient({"url": "https://safe.test"}, env)
    text = b"gateway refused model-secret " + b"." * 265 + b"safe-secret" + b"." * 300
    failure = (code, b"ignored" if stderr else text, text if stderr else b"")
    gateway(monkeypatch, *([failure] * ssh.MAX_RETRY_ATTEMPTS))
    with pytest.raises(ssh.client.SafeRequestError, match="attempts failed") as caught:
        execute.wait_for_campaign(pod, None)
    for message in (str(caught.value), capsys.readouterr().err):
        assert "gateway refused ***" in message and "ignored" not in message
        assert "safe-s" not in message and "model-secret" not in message
        assert "." * 300 not in message


@pytest.mark.parametrize(
    "command,reply,data,response",
    [
        (execute.build_upload_command(), execute.UPLOAD_REPLY, b"archive", b"uploaded\n"),
        (execute.build_start_command(), execute.START_REPLY, b"secret\nurl\n", b"launched\n"),
        (
            execute.build_output_report_command(["out/result.json"]),
            execute.REPORT_REPLY,
            b"",
            b"65534\nlisted\n",
        ),
    ],
    ids=["upload", "start", "report"],
)
def test_gateway_can_retry_an_undelivered_request(pod, monkeypatch, command, reply, data, response):
    gateway(monkeypatch, (1, b"", b"exec refused"), (0, response, b""))
    assert pod.run_command("campaign request", command, reply, data).group() == response


def test_an_exit_one_from_the_pod_shell_is_final(pod, monkeypatch, tmp_path):
    run = subprocess.run
    calls = tmp_path / "calls"

    def shell(argv, **kwargs):
        return run(["bash", "-c", argv[-1]], cwd=tmp_path, **kwargs)

    monkeypatch.setattr(subprocess, "run", shell)
    with pytest.raises(ssh.client.SafeRequestError, match="exited 1.*remote error"):
        pod.run_command(
            "upload", "echo called >> calls\necho 'remote error' >&2\nexit 1", execute.UPLOAD_REPLY
        )
    assert calls.read_text().splitlines() == ["called"]


def test_lost_launch_reply_never_restarts_the_worker(pod, monkeypatch, tmp_path):
    monkeypatch.setattr(execute, "POD_DIR", str(tmp_path))
    worker = tmp_path / "scripts/campaign/pod/run.sh"
    worker.parent.mkdir(parents=True)
    worker.write_text("echo started >> launches\n")
    run = subprocess.run

    def shell(argv, **kwargs):
        result = run(["bash", "-c", argv[-1]], **kwargs)
        if result.stdout.endswith(b"launched\n"):
            return subprocess.CompletedProcess(argv, 1, b"", b"reply lost")
        return result

    monkeypatch.setattr(subprocess, "run", shell)
    reply = pod.run_command("start", execute.build_start_command(), execute.START_REPLY, b"test\nurl\n")
    assert reply["state"] == b"launched-before"
    run(["flock", "-w", "3", str(tmp_path / "lock"), "true"], check=True)
    upload = pod.run_command("upload", execute.build_upload_command(), execute.UPLOAD_REPLY, b"new input")
    assert upload["state"] == b"launched-before"
    assert (tmp_path / "launches").read_text().splitlines() == ["started"]


@pytest.fixture
def session(monkeypatch, tmp_path):
    config = {"allowed_workspaces": ["dev"], "url": "https://safe.test"}
    env = {"SHEPHERD_SAFE_KNOWN_HOSTS": "[safe.test]:2222 ssh-rsa AAAA"}
    pod = {
        "podId": "gpu",
        "phase": "Running",
        "sshCommand": "ssh -o ServerAliveInterval=60 user.gpu.main.bash.dev@safe.test -p 2222",
    }
    details = {
        "workloadId": "job",
        "displayName": "test",
        "userId": "user",
        "workspaceId": "dev",
        "groupVersionKind": {"kind": "PyTorchJob"},
        "phase": "Running",
        "pods": [pod],
    }
    checks, sleeps = [], []

    class Safe:
        def request(self, method, path, body=None, tolerated=()):
            if path == "/users/self":
                return 200, {"id": "user"}
            if path.startswith("/publickeys"):
                return 200, {"totalCount": 0}
            assert path == "/workloads/job"
            checks.append(details["phase"])
            if details.get("unavailable"):
                raise ssh.client.SafeTransientError("control plane restarting")
            return 200, details

    def keygen(argv, **kwargs):
        assert argv[0] == "ssh-keygen"
        Path(argv[-1] + ".pub").write_text("ssh-ed25519 mock")
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", keygen)
    monkeypatch.setattr(ssh.time, "sleep", sleeps.append)
    with ssh.open_pod_session(Safe(), config, env, "job", "test", "dev", tmp_path) as (remote, _):
        yield remote, details, checks, sleeps


@pytest.mark.parametrize("phase", ["Failed", "Stopped", "Evicted", "Succeeded"])
def test_poll_stops_immediately_for_a_terminal_workload_or_pod(session, monkeypatch, phase):
    remote, details, checks, sleeps = session
    if phase == "Evicted":
        details["pods"][0].update(phase=phase, reason="node reclaimed")
    else:
        message = "PyTorchJob failed, details: " + "x" * 400 + " node reclaimed"
        details.update(phase=phase, conditions=[{"status": "True", "message": message}])
    gateway(monkeypatch, (1, b"", b"exec refused"))
    with pytest.raises(ssh.client.SafeRequestError, match=f"exec refused.*{phase}.*node reclaimed"):
        execute.wait_for_campaign(remote, None)
    assert len(checks) == 2 and not sleeps


@pytest.mark.parametrize("unavailable", [False, True])
def test_only_failed_polls_consult_safe_and_a_control_plane_restart_is_transient(
    session, monkeypatch, unavailable
):
    remote, details, checks, sleeps = session
    details["unavailable"] = unavailable
    gateway(
        monkeypatch,
        (1, b"", b""),
        (255, b"", b"disconnected"),
        (0, b"running\n", b""),
        (0, b"ended 0\n", b""),
    )
    assert execute.wait_for_campaign(remote, lambda _: None) == 0
    assert checks == ["Running"] * 3
    assert sleeps == [30, 30, 60]
