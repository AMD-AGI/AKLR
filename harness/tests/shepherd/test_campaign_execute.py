import contextlib
import datetime
import fcntl
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest
from fake_safe import (
    GATEWAY,
    KNOWN_HOSTS,
    LLM_KEY,
    LLM_URL,
    NAME,
    POD,
    SECRETS,
    USER,
    USER_KEY,
    WORKSPACE,
    FakeSafeApi,
    format_safe_timestamp,
    make_runner_environment,
    make_safe_config,
)

SCRIPTS = Path(__file__).resolve().parents[3] / "harness/automations/shepherd/scripts"
RETURNED = ("result.json", "changes.patch", "log_tail.txt")
TOOL_ENVIRONMENT = {"PATH", "HOME", "LC_ALL"}

FAKE_TOOL = """\
import json, os, shutil, subprocess, sys, time
here = os.path.dirname(os.path.abspath(__file__))
tool, args = os.path.basename(sys.argv[0]), sys.argv[1:]
data = sys.stdin.buffer.read() if tool == "ssh" else b""
known_hosts = None
for arg in args:
    if arg.startswith('UserKnownHostsFile="') and arg.endswith('"'):
        path = arg[len('UserKnownHostsFile="') : -1].replace("%%", "%")
        known_hosts = {"path": path, "text": open(path).read() if os.path.isfile(path) else None}
entry = {"tool": tool, "argv": args, "env": dict(os.environ), "stdin": data.decode(), "known_hosts": known_hosts}
with open(os.path.join(here, "..", "tools.jsonl"), "a") as log:
    log.write(json.dumps(entry) + "\\n")
if tool == "ssh-keygen":
    os.execv(REAL, [REAL] + args)
target = args[-1] if tool == "ssh" else args[-2]
faults_path = os.path.join(here, "..", "faults.json")
faults = json.load(open(faults_path)) if os.path.exists(faults_path) else {}
mode = None
for marker, modes in faults.items():
    if marker in target and modes:
        mode = modes.pop(0)
        json.dump(faults, open(faults_path, "w"))
        break
failed = 255 if tool == "ssh" else 1
if mode == "before":
    sys.exit(sys.stderr.write("kex_exchange_identification: Connection reset by peer\\n") and failed)
if mode == "hostkey":
    sys.exit(sys.stderr.write("Host key verification failed.\\n") and failed)
if mode == "missing":
    sys.exit(sys.stderr.write("scp: /root/shepherd/x: No such file or directory\\n") and 1)
if mode == "partial":
    open(args[-1], "wb").write(b"ta")
    sys.exit(sys.stderr.write("Connection closed by remote host\\n") and 1)
if mode == "hang":
    time.sleep(60)
if mode == "empty":
    sys.exit(0)
if tool == "scp":
    shutil.copyfile(target.split(":", 1)[1], args[-1])
    code = 0
elif mode in ("silent", "truncated"):
    ran = subprocess.run(["bash", "-c", target], input=data, capture_output=True)
    sys.stdout.buffer.write(ran.stdout[: len(ran.stdout) // 2] if mode == "truncated" else b"")
    code = 0
else:
    code = subprocess.run(["bash", "-c", target], input=data).returncode
sys.exit(failed if mode == "after" else code)
"""
RUN_IN_POD = """\
#!/usr/bin/env bash
control=CONTROL
echo run >> "$control/runs"
printf '%s\\n%s\\n' "${ANTHROPIC_API_KEY-unset}" "${ANTHROPIC_BASE_URL-unset}" > "$control/received"
pwd > "$control/cwd"
echo "campaign line 1"
if [[ -e $control/orphan ]]; then
  sleep 60 > /dev/null 2>&1 &
  echo $! > "$control/child"
  kill -9 $PPID
  exit 0
fi
[[ -e $control/sleep ]] && sleep "$(cat "$control/sleep")"
uid=$(cat "$control/uid" 2>/dev/null || echo 65534)
[[ $uid == none ]] || echo "$uid" > uid
if [[ -f campaign/spec.json ]]; then dirs=(campaign/out); else
  dirs=(); for spec in campaign/[0-9]/spec.json; do index=${spec#campaign/}; dirs+=("campaign/out/${index%%/*}"); done
fi
[[ -e $control/nofiles ]] && dirs=()
for dir in "${dirs[@]}"; do
  mkdir -p "$dir"
  cat "$control/result" > "$dir/result.json" 2>/dev/null || echo '{"stage": "done"}' > "$dir/result.json"
  : > "$dir/changes.patch"; echo tail > "$dir/log_tail.txt"
  echo junk > "$dir/extra.txt"
  if [[ -e $control/link ]]; then rm "$dir/result.json"; ln -s "$control/victim" "$dir/result.json"; fi
done
echo "campaign line 2"
exit "$(cat "$control/exit" 2>/dev/null || echo 0)"
"""


@pytest.fixture
def execute():
    spec = importlib.util.spec_from_file_location("campaign_execute", SCRIPTS / "campaign/execute.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def safe(execute, monkeypatch):
    fake = FakeSafeApi()
    monkeypatch.setattr(execute.workload, "send_http_request", fake)
    monkeypatch.setattr(execute.ssh, "POD_POLL_INTERVAL_SECONDS", 0)
    return fake


@pytest.fixture
def slept():
    return []


@pytest.fixture
def fake_pod(execute, monkeypatch, tmp_path, slept):
    def record_sleep(seconds):
        slept.append(seconds)
        time.sleep(min(seconds, 0.1))

    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("ssh", "scp", "ssh-keygen"):
        (tools / name).write_text(
            f"#!{sys.executable}\n" + FAKE_TOOL.replace("REAL", repr(shutil.which(name)))
        )
        (tools / name).chmod(0o755)
    control = tmp_path / "control"
    control.mkdir()
    (control / "victim").write_text("root's own file\n")
    scripts = tmp_path / "scripts"
    shutil.copytree(SCRIPTS, scripts, ignore=shutil.ignore_patterns("__pycache__"))
    (scripts / "campaign/run_in_pod.sh").write_text(RUN_IN_POD.replace("CONTROL", str(control)))
    (scripts / "campaign/__pycache__").mkdir()
    (scripts / "campaign/__pycache__/manager.cpython-312.pyc").write_bytes(b"\0stale")
    monkeypatch.setattr(execute, "SCRIPTS_DIR", scripts)
    monkeypatch.setattr(execute, "POD_DIR", str(tmp_path / "root/shepherd"))
    monkeypatch.setattr(execute, "time", types.SimpleNamespace(sleep=record_sleep))
    yield tmp_path
    child = control / "child"
    if child.exists():
        with contextlib.suppress(ProcessLookupError):
            os.kill(int(child.read_text()), signal.SIGKILL)


def stage_campaign(tmp_path, campaigns=1, extra=(), runner="runner"):
    campaign = tmp_path / runner / "campaign"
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


def status_calls(tmp_path):
    return [call for call in tool_calls(tmp_path, "ssh") if "-E 75" in call["argv"][-1]]


def run(execute, capsys, tmp_path, faults=None, **env):
    if faults:
        (tmp_path / "faults.json").write_text(json.dumps(faults))
    code = execute.main(
        ["--config", str(make_safe_config(tmp_path))], make_runner_environment(tmp_path, **env)
    )
    printed = capsys.readouterr()
    assert not any(secret in printed.out + printed.err for secret in SECRETS)
    return code, printed.out, printed.err


def fetched_outputs(tmp_path, subdir="", runner="runner"):
    out = tmp_path / runner / "campaign/out" / subdir
    return sorted(path.name for path in out.iterdir() if path.is_file()) if out.is_dir() else []


def campaign_run_count(tmp_path):
    return (tmp_path / "control/runs").read_text().count("run")


def test_execute_runs_campaign_once_and_downloads_outputs(execute, safe, fake_pod, capsys, tmp_path):
    stage_campaign(tmp_path)
    code, out, err = run(execute, capsys, tmp_path)
    assert code == 0, err
    shepherd = tmp_path / "root/shepherd"
    uploaded = {
        path.relative_to(shepherd / "scripts").as_posix() for path in (shepherd / "scripts").rglob("*")
    }
    assert {"campaign/run_in_pod.sh", "campaign/manager.py", "campaign/runtime/entrypoint.sh"} <= uploaded
    assert not {"campaign/execute.py", "safe/ssh.py", "safe/workload.py", "release.py"} & uploaded
    assert not any("__pycache__" in name or name.endswith(".pyc") for name in uploaded)
    assert sorted(path.name for path in (shepherd / "campaign").iterdir()) == [
        "container.env",
        "out",
        "spec.json",
    ]
    assert (shepherd / "campaign/container.env").read_text() == "MAIN_SHA=0123\nEFFORT=high\n"
    assert campaign_run_count(tmp_path) == 1
    assert (tmp_path / "control/cwd").read_text().strip() == str(shepherd)
    assert (tmp_path / "control/received").read_text() == f"{LLM_KEY}\n{LLM_URL}\n"
    assert "campaign line" not in out + err
    assert "uid 65534" in out
    assert fetched_outputs(tmp_path) == sorted(RETURNED)
    assert json.loads((tmp_path / "runner/campaign/out/result.json").read_text()) == {"stage": "done"}
    [posted] = safe.sent("POST", "/publickeys")
    assert posted["body"]["description"] == f"aklr-shepherd:{NAME}"
    key_type, _, comment = posted["body"]["publicKey"].split(" ")
    assert (key_type, comment) == ("ssh-ed25519", f"aklr-shepherd:{NAME}")
    assert safe.keys == [] and len(safe.sent("DELETE", "/publickeys/")) == 1


def test_uploaded_scripts_run_manager_standalone(execute, safe, fake_pod, capsys, tmp_path):
    stage_campaign(tmp_path)
    code, _, err = run(execute, capsys, tmp_path)
    assert code == 0, err
    manager = tmp_path / "root/shepherd/scripts/campaign/manager.py"
    ran = subprocess.run(
        [sys.executable, "-I", "-B", str(manager), "collect-outputs", "--help"],
        capture_output=True,
        text=True,
    )
    assert ran.returncode == 0, ran.stderr


def test_ssh_tools_trust_only_pinned_gateway_without_secrets(execute, safe, fake_pod, capsys, tmp_path):
    stage_campaign(tmp_path)
    code, _, err = run(execute, capsys, tmp_path, USER_APIKEY=USER_KEY)
    assert code == 0, err
    calls = tool_calls(tmp_path)
    assert {call["tool"] for call in calls} == {"ssh", "scp", "ssh-keygen"}
    for call in calls:
        assert set(call["env"]) - {"PWD", "SHLVL", "_"} <= TOOL_ENVIRONMENT, call["tool"]
        assert not any(secret in " ".join(call["argv"]) for secret in SECRETS)
        assert not any(secret in value for secret in SECRETS for value in call["env"].values())
        if call["tool"] != "ssh-keygen":
            argv = " ".join(call["argv"])
            assert "-F /dev/null" in argv and "StrictHostKeyChecking=yes" in argv
            assert "GlobalKnownHostsFile=/dev/null" in argv and "IdentityAgent=none" in argv
            assert f"{USER}.{POD}.pytorch.bash.{WORKSPACE}@{GATEWAY}" in argv
    carrying = [call for call in calls if LLM_KEY in call["stdin"]]
    assert len(carrying) == 1 and carrying[0]["tool"] == "ssh"
    assert_known_hosts_bound_to_one_removed_file(calls, tmp_path / "runner")


def assert_known_hosts_bound_to_one_removed_file(calls, runner_temp):
    transfers = [call for call in calls if call["tool"] != "ssh-keygen"]
    assert {call["tool"] for call in transfers} == {"ssh", "scp"}
    paths = set()
    for call in transfers:
        assert call["known_hosts"] is not None, call["argv"]
        assert call["known_hosts"]["text"] == KNOWN_HOSTS
        paths.add(call["known_hosts"]["path"])
    [path] = paths
    known_hosts_file = Path(path)
    assert known_hosts_file.parent.parent == runner_temp
    assert known_hosts_file.parent.name.startswith("shepherd-ssh-")
    assert not known_hosts_file.parent.exists()


def test_known_hosts_path_with_space_and_percent_is_quoted(execute, safe, fake_pod, capsys, tmp_path):
    runner = "runner temp %d"
    stage_campaign(tmp_path, runner=runner)
    code, _, err = run(execute, capsys, tmp_path, RUNNER_TEMP=str(tmp_path / runner))
    assert code == 0, err
    calls = tool_calls(tmp_path)
    assert_known_hosts_bound_to_one_removed_file(calls, tmp_path / runner)
    transfers = [call for call in calls if call["tool"] != "ssh-keygen"]
    work_dir = Path(transfers[0]["known_hosts"]["path"]).parent
    identity = f'IdentityFile="{str(work_dir).replace("%", "%%")}/id_ed25519"'
    for call in transfers:
        assert "-i" not in call["argv"] and identity in call["argv"], call["argv"]
    assert fetched_outputs(tmp_path, runner=runner) == sorted(RETURNED)


@pytest.mark.parametrize(
    "runner", ['runner "temp', "runner ${HOME}", "runner ${"], ids=["quote", "variable", "open-variable"]
)
def test_runner_temp_ssh_cannot_take_does_nothing(execute, safe, fake_pod, capsys, tmp_path, runner):
    stage_campaign(tmp_path, runner=runner)
    code, _, err = run(execute, capsys, tmp_path, RUNNER_TEMP=str(tmp_path / runner))
    assert code == 2 and "which ssh cannot take" in err
    assert safe.calls == [] and tool_calls(tmp_path) == []
    assert [path.name for path in (tmp_path / runner).iterdir()] == ["campaign"]


def test_execute_rejects_known_hosts_without_the_gateway(execute, safe, fake_pod, capsys, tmp_path):
    stage_campaign(tmp_path)
    known_hosts = KNOWN_HOSTS.replace(":2222", ":2223")
    code, _, err = run(execute, capsys, tmp_path, SHEPHERD_SAFE_KNOWN_HOSTS=known_hosts)
    assert code == 1 and "known_hosts pins no key" in err
    assert not safe.sent("POST") and tool_calls(tmp_path) == []


def test_multiple_campaigns_round_trip_by_index(execute, safe, fake_pod, capsys, tmp_path):
    stage_campaign(tmp_path, campaigns=2)
    code, _, err = run(execute, capsys, tmp_path)
    assert code == 0, err
    uploaded = tmp_path / "root/shepherd/campaign"
    assert json.loads((uploaded / "1/spec.json").read_text()) == {"id": "c1"}
    assert fetched_outputs(tmp_path, "0") == fetched_outputs(tmp_path, "1") == sorted(RETURNED)


@pytest.mark.parametrize(
    ("campaigns", "extra"),
    [
        (1, ("out/result.json",)),
        (1, ("notes.txt",)),
        (1, ("0/spec.json",)),
        (0, ("1/spec.json", "2/spec.json")),
        (2, ("1/notes.txt",)),
        (5, ()),
    ],
    ids=[
        "old-outputs",
        "unknown-file",
        "single-and-indexed",
        "indexes-with-a-gap",
        "unknown-in-index",
        "too-many",
    ],
)
def test_unexpected_runner_files_fail_before_ssh(execute, safe, fake_pod, capsys, tmp_path, campaigns, extra):
    stage_campaign(tmp_path, campaigns=campaigns, extra=extra)
    code, _, err = run(execute, capsys, tmp_path)
    assert code == 2 and "campaign" in err
    assert tool_calls(tmp_path) == [] and safe.calls == []


def test_missing_container_env_fails_before_ssh(execute, safe, fake_pod, capsys, tmp_path):
    (stage_campaign(tmp_path) / "container.env").unlink()
    code, _, err = run(execute, capsys, tmp_path)
    assert code == 2 and "container.env" in err
    assert tool_calls(tmp_path) == [] and safe.calls == []


def test_failed_campaign_keeps_exit_code_and_diagnostics(execute, safe, fake_pod, capsys, tmp_path):
    stage_campaign(tmp_path)
    (tmp_path / "control/exit").write_text("3")
    (tmp_path / "control/result").write_text("not json")
    code, _, err = run(execute, capsys, tmp_path)
    assert code == 3 and "result.json is not JSON" in err
    assert fetched_outputs(tmp_path) == ["changes.patch", "log_tail.txt"] and safe.keys == []


@pytest.mark.parametrize("uid", ["0", "none"])
def test_campaign_not_run_as_65534_fails(execute, safe, fake_pod, capsys, tmp_path, uid):
    stage_campaign(tmp_path)
    (tmp_path / "control/uid").write_text(uid)
    code, _, err = run(execute, capsys, tmp_path)
    assert code == 1 and "65534" in err
    assert safe.keys == []


@pytest.mark.parametrize(
    ("setup", "message"),
    [("nofiles", "lacks result.json, changes.patch, log_tail.txt"), ("result", "is not a JSON object")],
    ids=["nothing", "result-not-an-object"],
)
def test_successful_campaign_without_all_outputs_fails(
    execute, safe, fake_pod, capsys, tmp_path, setup, message
):
    stage_campaign(tmp_path)
    (tmp_path / "control" / setup).write_text("[1]")
    code, _, err = run(execute, capsys, tmp_path)
    assert code == 1 and message in err
    assert "result.json" not in fetched_outputs(tmp_path) and safe.keys == []


def test_symlinked_output_is_not_downloaded(execute, safe, fake_pod, capsys, tmp_path):
    stage_campaign(tmp_path)
    (tmp_path / "control/link").write_text("")
    code, _, err = run(execute, capsys, tmp_path)
    assert code == 1 and "lacks result.json" in err
    assert fetched_outputs(tmp_path) == ["changes.patch", "log_tail.txt"]
    assert all("result.json" not in " ".join(call["argv"]) for call in tool_calls(tmp_path, "scp"))


@pytest.mark.parametrize(
    "faults",
    [
        {"uploaded": ["after", "before"]},
        {"flock -n 9": ["after", "before"]},
        {"-E 75": ["after", "before"]},
        {"out/changes.patch": ["before"]},
    ],
    ids=["at-upload", "at-start", "while-waiting", "while-fetching"],
)
def test_reconnect_does_not_restart_campaign(execute, safe, fake_pod, capsys, tmp_path, faults):
    stage_campaign(tmp_path)
    code, _, err = run(execute, capsys, tmp_path, faults)
    assert code == 0, err
    assert campaign_run_count(tmp_path) == 1
    assert fetched_outputs(tmp_path) == sorted(RETURNED)


@pytest.mark.parametrize(
    ("faults", "tool"),
    [({"uploaded": ["hostkey"] * 3}, "ssh"), ({"out/result.json": ["missing"] * 3}, "scp")],
    ids=["host-key", "missing-file"],
)
def test_non_retryable_ssh_errors_fail_immediately(execute, safe, fake_pod, capsys, tmp_path, faults, tool):
    stage_campaign(tmp_path)
    code, _, err = run(execute, capsys, tmp_path, faults)
    assert code == 1
    [marker] = faults
    assert len([call for call in tool_calls(tmp_path, tool) if marker in " ".join(call["argv"])]) == 1
    assert safe.keys == []


def test_partial_download_is_not_published(execute, safe, fake_pod, capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(execute.ssh, "MAX_RETRY_ATTEMPTS", 2)
    stage_campaign(tmp_path)
    code, _, err = run(execute, capsys, tmp_path, {"out/log_tail.txt": ["partial"] * 2})
    assert code == 1 and "log_tail.txt" in err
    assert len([call for call in tool_calls(tmp_path, "scp") if "out/log_tail.txt" in call["argv"][-2]]) == 2
    assert fetched_outputs(tmp_path) == ["changes.patch", "result.json"]


def test_status_waits_for_campaign_completion(execute, safe, fake_pod, capsys, tmp_path, slept):
    stage_campaign(tmp_path)
    (tmp_path / "control/sleep").write_text("2")
    code, _, err = run(execute, capsys, tmp_path)
    assert code == 0, err
    assert len(status_calls(tmp_path)) > 1
    assert slept and max(slept) <= 60
    assert campaign_run_count(tmp_path) == 1


def run_status_command(execute, pod_dir):
    return subprocess.run(
        ["bash", "-c", execute.build_status_command()], capture_output=True, timeout=5, cwd=pod_dir.parent
    )


def test_status_probe_answers_at_once_while_campaign_runs(execute, fake_pod, tmp_path):
    execute.STATUS_WAIT_SECONDS = 30
    pod_dir = Path(execute.POD_DIR)
    pod_dir.mkdir(parents=True)
    (pod_dir / "started").write_text("")
    with open(pod_dir / "lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        probe = run_status_command(execute, pod_dir)
    assert (probe.returncode, probe.stdout) == (0, b"running\n")


@pytest.mark.parametrize(
    ("files", "returncode", "stdout"),
    [
        ({}, 0, b"unlaunched\n"),
        ({"started": ""}, 0, b"lost\n"),
        ({"started": "", "exit_code": "3\n"}, 0, b"ended 3\n"),
        ({"started": "", "exit_code": "x\n"}, 96, b""),
        ({"started": "", "exit_code": ""}, 96, b""),
    ],
    ids=["unlaunched", "lost", "ended", "garbled-exit-code", "empty-exit-code"],
)
def test_status_command_reports_each_pod_state(execute, fake_pod, tmp_path, files, returncode, stdout):
    pod_dir = Path(execute.POD_DIR)
    pod_dir.mkdir(parents=True)
    for name, text in files.items():
        (pod_dir / name).write_text(text)
    probe = run_status_command(execute, pod_dir)
    assert (probe.returncode, probe.stdout) == (returncode, stdout)


@pytest.mark.parametrize(
    "faults",
    [
        {"uploaded": ["empty", "silent", "truncated"]},
        {"flock -n 9": ["empty", "silent", "truncated"]},
        {"-E 75": ["empty", "silent", "truncated"]},
        {"head -c 20 uid": ["empty", "silent", "truncated"]},
    ],
    ids=["at-upload", "at-start", "while-waiting", "at-report"],
)
def test_incomplete_reply_is_read_again_without_restart(execute, safe, fake_pod, capsys, tmp_path, faults):
    stage_campaign(tmp_path)
    code, out, err = run(execute, capsys, tmp_path, faults)
    assert code == 0, err
    assert campaign_run_count(tmp_path) == 1
    assert fetched_outputs(tmp_path) == sorted(RETURNED)
    assert "uid 65534" in out and err.count("incomplete or malformed") == 3


def test_reply_that_stays_incomplete_is_refused(execute, safe, fake_pod, capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(execute.ssh, "MAX_RETRY_ATTEMPTS", 2)
    stage_campaign(tmp_path)
    (tmp_path / "control/sleep").write_text("1")
    code, _, err = run(execute, capsys, tmp_path, {"-E 75": ["truncated", "truncated"]})
    assert code == 1 and "2 attempts failed" in err and "bytes" in err
    assert "runn" not in err and "b'" not in err
    assert campaign_run_count(tmp_path) == 1 and safe.keys == []


def test_lost_worker_fails_without_restart(execute, safe, fake_pod, capsys, tmp_path):
    stage_campaign(tmp_path)
    (tmp_path / "control/orphan").write_text("")
    started = time.monotonic()
    code, _, err = run(execute, capsys, tmp_path)
    assert time.monotonic() - started < 20
    assert code == 1 and "without an exit code" in err
    assert campaign_run_count(tmp_path) == 1 and status_calls(tmp_path) and safe.keys == []
    code, _, err = run(execute, capsys, tmp_path)
    assert code == 1 and campaign_run_count(tmp_path) == 1


def test_key_kept_after_rejected_post_is_removed(execute, safe, fake_pod, capsys, tmp_path):
    stage_campaign(tmp_path)

    def inserted_then_failed(method, path, payload):
        safe.add_key(
            payload["description"], payload["publicKey"], format_safe_timestamp(datetime.timedelta())
        )
        return 400, {"message": "rejected"}

    safe.answers[("POST", "/publickeys")] = inserted_then_failed
    code, _, err = run(execute, capsys, tmp_path)
    assert code == 1 and "400" in err
    assert safe.keys == [] and tool_calls(tmp_path, "ssh") == []


def test_only_posted_key_is_removed(execute, safe, fake_pod, capsys, tmp_path):
    stage_campaign(tmp_path)
    old = format_safe_timestamp(-datetime.timedelta(hours=9))
    marker = f"aklr-shepherd:{NAME}"
    twin = safe.add_key(marker, f"ssh-ed25519 AAAAother {marker}", old)
    other = safe.add_key("aklr-shepherd:shepherd-1-1", "ssh-ed25519 AAAAx aklr-shepherd:shepherd-1-1", old)
    personal = safe.add_key("laptop", "ssh-ed25519 AAAAlaptop me@laptop", "2020-01-01T00:00:00")
    code, _, err = run(execute, capsys, tmp_path)
    assert code == 0, err
    assert sorted(key["id"] for key in safe.keys) == [twin, other, personal]


def test_cancelled_execute_removes_key(execute, safe, fake_pod, capsys, tmp_path):
    stage_campaign(tmp_path)
    previous = signal.getsignal(signal.SIGTERM)
    timer = threading.Timer(2.0, os.kill, (os.getpid(), signal.SIGTERM))
    timer.start()
    try:
        code, _, err = run(execute, capsys, tmp_path, {"-E 75": ["hang"]})
    finally:
        timer.cancel()
    assert code == 128 + signal.SIGTERM and "SIGTERM" in err
    assert safe.keys == [] and len(safe.sent("DELETE", "/publickeys/")) == 1
    assert signal.getsignal(signal.SIGTERM) == previous


def test_key_removal_failure_fails(execute, safe, fake_pod, capsys, tmp_path):
    stage_campaign(tmp_path)
    safe.answers[("DELETE", "/publickeys/")] = (403, {"message": "denied"})
    code, _, err = run(execute, capsys, tmp_path)
    assert code == 1 and "could not remove" in err
    assert fetched_outputs(tmp_path) == sorted(RETURNED)


@pytest.mark.parametrize(
    "env",
    [
        {"WORKLOAD_ID": "../w"},
        {"GITHUB_RUN_ATTEMPT": "0"},
        {"ANTHROPIC_API_KEY": None},
        {"ANTHROPIC_API_KEY": "two\nlines"},
        {"ANTHROPIC_BASE_URL": ""},
        {"RUNNER_TEMP": None},
        {"SHEPHERD_SAFE_KNOWN_HOSTS": None},
        {"SHEPHERD_SAFE_KNOWN_HOSTS": ""},
    ],
    ids=[
        "workload",
        "attempt",
        "no-model-key",
        "newline",
        "no-model-url",
        "no-runner-temp",
        "no-known-hosts",
        "empty-known-hosts",
    ],
)
def test_invalid_environment_does_nothing(execute, safe, fake_pod, capsys, tmp_path, env):
    stage_campaign(tmp_path)
    code, _, _ = run(execute, capsys, tmp_path, **env)
    assert code == 2
    assert safe.calls == [] and tool_calls(tmp_path) == []
