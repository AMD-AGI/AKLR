import contextlib
import io
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "automations/shepherd"
sys.path.insert(0, str(ROOT / "scripts"))
from campaign import execute
from safe import book, ssh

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


def test_wait_records_allocation_even_when_the_gateway_never_becomes_ready(tmp_path, monkeypatch):
    details = {"phase": "Failed", "startTime": "2026-12-16T00:20:00"}
    monkeypatch.setattr(ssh, "fetch_safe_user_id", lambda client: "u")
    monkeypatch.setattr(ssh.client, "SafeClient", lambda config, environ: None)
    monkeypatch.setattr(ssh.workload, "fetch_verified_workload", lambda *args: details)
    env = dict(
        GITHUB_REPOSITORY_ID="1",
        GITHUB_RUN_ID="77",
        GITHUB_RUN_ATTEMPT="2",
        WORKLOAD_ID="shepherd-1-77-2",
        WORKSPACE="crusoe-hyperloom-dev",
        SHEPHERD_SAFE_KNOWN_HOSTS="global.primus-safe.amd.com ssh-rsa AAAA",
        RUNNER_TEMP=str(tmp_path),
    )
    assert ssh.main(["wait", "--config", str(ROOT / "workflows/shared/safe-mcp.md")], env) == 1
    assert json.loads((tmp_path / "allocation.json").read_text()) == {
        "workload_id": env["WORKLOAD_ID"],
        "start": details["startTime"],
    }


def gateway(monkeypatch, *responses):
    replies = iter(responses)

    def run(argv, **kwargs):
        assert argv[0] == "ssh"
        return subprocess.CompletedProcess(argv, *next(replies))

    monkeypatch.setattr(subprocess, "run", run)


@pytest.mark.parametrize("exit_code", [0, 17])
def test_book_keeps_partial_results_across_disconnect_and_revoke_failure(
    pod, tmp_path, monkeypatch, exit_code
):
    claims = tmp_path / "book-verify"
    claims.mkdir()
    (claims / "manifest.json").write_text('{"claims":[]}')
    monkeypatch.chdir(tmp_path)
    (tmp_path / "stack.json").write_text(json.dumps({"aiter": "a" * 40}))
    env = dict(
        GITHUB_REPOSITORY_ID="1",
        GITHUB_RUN_ID="77",
        GITHUB_RUN_ATTEMPT="2",
        WORKLOAD_ID="shepherd-1-77-2",
        WORKSPACE="crusoe-hyperloom-dev",
        RUNNER_TEMP=str(tmp_path),
        GITHUB_REPOSITORY="org/repo",
        GITHUB_SERVER_URL="https://github.com",
        BOOK_HEAD="a" * 40,
        BOOK_PR="13",
        BOOK_ROUND="2",
        SAFE_API_KEY="fake",
    )
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    @contextlib.contextmanager
    def session(*args):
        yield pod, "gpu"
        raise ssh.SafeRequestError("revoke failed")

    checkpoint = b'{"complete":false,"claims":{"done":{"status":"PASS"}}}'

    def download(remote, local):
        saved = tmp_path / "book-verify-results/results.json"
        assert json.loads(saved.read_text())["claims"]["done"]["status"] == "PASS"
        content = json.dumps({"complete": exit_code == 0, "claims": {"done": {"status": "PASS"}}}).encode()
        with tarfile.open(local, "w:gz") as archive:
            member = tarfile.TarInfo("results.json")
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))

    monkeypatch.setattr(ssh, "open_pod_session", session)
    monkeypatch.setattr(pod, "download_file", download)
    gateway(
        monkeypatch,
        (0, b"launched\n", b""),
        (1, b"", b"gateway restart"),
        (0, b"running\n" + checkpoint, b""),
        (0, f"ended {exit_code}\n".encode(), b""),
    )
    with pytest.raises(ssh.SafeRequestError, match="revoke failed"):
        book.main()

    result = json.loads((tmp_path / "book-verify-results/results.json").read_text())
    assert result["claims"]["done"]["status"] == "PASS" and result["complete"] == (exit_code == 0)
    assert (result["pr"], result["round"]) == (13, 2)


@pytest.mark.parametrize(
    ("gpus", "code", "seen"),
    [
        (8, 17, rb"writable /\S+/tmp\.\w+/home /\S+/tmp\.\w+/aiter-root\n.*clone-failed"),
        (7, 1, rb"7 GPUs visible, the claims run on GPUs 0-7"),
        (0, 1, rb"no ROCm GPU"),
    ],
)
def test_book_setup_sees_the_venv_image_and_returns_its_failure_tail(tmp_path, gpus, code, seen):
    image = tmp_path / "image"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(image)], check=True)
    site = Path(
        subprocess.run(
            [image / "bin/python", "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    (site / "torch").mkdir()
    (site / "torch/__init__.py").write_text(
        f"class version:\n    hip = '7.0'\nclass cuda:\n    is_available = staticmethod(lambda: {gpus} > 0)\n"
        f"    device_count = staticmethod(lambda: {gpus})\n"
    )
    (site / "triton.py").write_text("__version__ = '3.8.0'\n")
    fake = tmp_path / "fakes/git"
    fake.parent.mkdir()
    fake.write_text(
        "#!/bin/sh\nprintf '%3000s\\n' x\n"
        'touch "$HOME/probe" && mkdir -p "$AITER_ROOT_DIR/build" && echo "writable $HOME $AITER_ROOT_DIR"\n'
        "echo clone-failed >&2\nexit 17\n"
    )
    fake.chmod(0o755)
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz"):
        pass
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/safe/book.sh")],
        input=data.getvalue(),
        capture_output=True,
        env={"PATH": f"{fake.parent}:{image}/bin:/usr/bin:/bin", "TMPDIR": str(tmp_path)},
    )
    assert result.returncode == code and re.search(seen, result.stderr, re.S)
    assert len(result.stderr) <= 2000


def test_book_worker_keeps_only_the_named_image_switches(tmp_path, monkeypatch):
    image_environ = tmp_path / "environ"
    image_environ.write_bytes(
        b"ROCM_HOME=/opt/rocm sdk\0ROCM_PATH=/opt/rocm sdk\0SGLANG_USE_AITER=1\0SGLANG_MOE_PADDING=1\0"
        b"HIP_FORCE_DEV_KERNARG=1\0HSA_NO_SCRATCH_RECLAIM=1\0TORCHINDUCTOR_MAX_AUTOTUNE=1\0"
        b"SGLANG_SET_CPU_AFFINITY=1\0NCCL_MIN_NCHANNELS=112\0SGLANG_USE_AITER_X=1\0SAFE_API_KEY=secret\0"
    )
    fakes = tmp_path / "fakes"
    fakes.mkdir()
    (fakes / "setpriv").write_text('#!/bin/sh\nwhile [ "$1" != env ]; do shift; done\nexec "$@"\n')
    (fakes / "timeout").write_text(f"#!/bin/sh\ncat /proc/$$/environ > {tmp_path}/kept\n")
    for fake in fakes.iterdir():
        fake.chmod(0o755)
    (tmp_path / "stack.json").write_text(json.dumps({"aiter": "a" * 40}))
    (tmp_path / "claims").mkdir()
    (tmp_path / "claims.tgz").write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(book, "IMAGE_ENVIRON", str(image_environ))
    started = []

    def start_worker(command, prepare):
        started.append(command)
        raise RuntimeError("started")

    monkeypatch.setattr(book.ssh, "start_worker", start_worker)
    with pytest.raises(RuntimeError, match="started"):
        book.run_book(
            None, tmp_path / "claims", tmp_path, {"BOOK_HEAD": "b" * 40, "GITHUB_REPOSITORY": "o/r"}
        )
    subprocess.run(
        ["bash", "-c", started[0]],
        cwd=tmp_path,
        env={"PATH": f"{fakes}:/usr/bin:/bin", "LD_LIBRARY_PATH": "/rocm/lib"},
        check=True,
    )

    kept = dict(entry.split("=", 1) for entry in (tmp_path / "kept").read_text().split("\0") if entry)
    assert kept == {
        "PATH": f"{fakes}:/usr/bin:/bin",
        "LD_LIBRARY_PATH": "/rocm/lib",
        "ROCM_HOME": "/opt/rocm sdk",
        "ROCM_PATH": "/opt/rocm sdk",
        "SGLANG_USE_AITER": "1",
        "SGLANG_MOE_PADDING": "1",
        "HIP_FORCE_DEV_KERNARG": "1",
        "HSA_NO_SCRATCH_RECLAIM": "1",
        "TORCHINDUCTOR_MAX_AUTOTUNE": "1",
    }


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


def test_poll_reports_each_observed_transition_once(pod, monkeypatch, capsys):
    replies = [b"running\n0\nphase 1 running\n"] * 2 + [b"running\n0\nphase 1 validating\n", b"ended 0\n"]
    gateway(monkeypatch, *((0, reply, b"") for reply in replies))
    kept = []
    assert execute.wait_for_campaign(pod, kept.append) == 0
    assert kept == [{0}] * 3
    assert capsys.readouterr().out.splitlines() == ["campaign-phase-1-running", "campaign-phase-1-validating"]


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
