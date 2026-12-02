"""Exercise spur jobs against a fake login node: `ssh` runs the command here, beside fake spur, squeue and docker."""

import importlib.util
import os
import stat
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "automations/shepherd/foreman/scripts"
KEY = "-----BEGIN OPENSSH PRIVATE KEY-----\nssh-secret-0123456789\n-----END OPENSSH PRIVATE KEY-----\n"
MODEL_KEY = "model-secret-0123456789"

FAKES = {
    # The login node: whatever the destination, the command runs here; the options are recorded.
    "ssh": '#!/bin/bash\nprintf "%s\\n" "$@" > "$FAKE/ssh.args"\n[[ -e $FAKE/unreachable ]] && exit 255\nexec bash -s\n',
    "spur": """#!/bin/bash
case $1 in
  submit)
    if [[ -e $FAKE/refuse ]]; then cat "$FAKE/refuse" >&2; exit 1; fi
    printf '%s\\n' "$@" > "$FAKE/submit.args"; echo PENDING\\|Priority > "$FAKE/queue"; echo 41 ;;
  cancel) echo "$2" >> "$FAKE/cancelled"; rm -f "$FAKE/queue" ;;
  history) cat "$FAKE/history" 2> /dev/null ;;
esac
""",
    "squeue": '#!/bin/bash\ncat "$FAKE/queue" 2> /dev/null\n',
    # The node's docker: runs the container's command here, with its --env-file and its mount.
    "docker": """#!/usr/bin/env python3
import os, sys
args = sys.argv[1:]
if args[0] != "run":
    sys.exit(0)
open(os.environ["FAKE"] + "/docker.args", "w").write("\\n".join(args))
env, mount = dict(os.environ), None
for index, arg in enumerate(args):
    if arg == "--env-file":
        for line in open(args[index + 1]).read().splitlines():
            name, _, value = line.partition("=")
            env[name] = value
    elif arg == "-e":
        name, _, value = args[index + 1].partition("=")
        env[name] = value
    elif arg == "-v":
        mount = args[index + 1].split(":")[0]
env["SHEPHERD_DIR"] = mount
os.execvpe(sys.executable, [sys.executable, mount + "/safe_job.py", "pod", "--exit"], env)
""",
}


@pytest.fixture
def spur(tmp_path, monkeypatch):
    fake = tmp_path / "fake"
    fake.mkdir()
    for name, text in FAKES.items():
        (fake / name).write_text(text)
        (fake / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE", str(fake))
    monkeypatch.setenv("SHEPHERD_SPUR_LOGIN", "bot@login.example")
    monkeypatch.setenv("SHEPHERD_SPUR_SSH_KEY", KEY)
    monkeypatch.setenv("SHEPHERD_SPUR_KNOWN_HOSTS", "login.example ssh-ed25519 AAAA")
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("spur_job", SCRIPTS / "spur_job.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = {
        "execution": {
            "image": "registry/image@sha256:abc",
            "spur": {
                "root": str(tmp_path / "jobs"),
                "partition": "part",
                "account": "acct",
                "qos": "acct-qos",
                "gpus_per_node": 8,
                "queue_minutes": 45,
            },
        }
    }
    job = module.Spur(config)
    job.fake, job.directory, job.module, job.config = fake, tmp_path / "jobs/shp-5-b1", module, config
    return job


def submit(
    spur, tmp_path, script="echo hi; echo K=$ANTHROPIC_API_KEY > $OUTPUT/seen; cp $INPUT/specs.json $OUTPUT/"
):
    (tmp_path / "input").mkdir(exist_ok=True)
    (tmp_path / "input/specs.json").write_text("[1]")
    env = {"ANTHROPIC_API_KEY": MODEL_KEY, "MAIN_SHA": "abc"}
    return spur.submit("shp-5-b1", script.encode(), 90, env, tmp_path / "input")


def run_job(spur):
    """What the node does once the job starts: the job script, its output to the job's log."""
    with open(spur.directory / "log", "w") as log:
        subprocess.run(
            ["bash", str(spur.directory / "job.sh")], stdout=log, stderr=subprocess.STDOUT, check=True
        )


def test_submit_leaves_one_exclusive_job_under_the_policys_account_and_qos(spur, tmp_path):
    assert submit(spur, tmp_path) == {"name": "shp-5-b1"}
    args = (spur.fake / "submit.args").read_text().split("\n")
    for option, value in (
        ("-J", "shp-5-b1"),
        ("-p", "part"),
        ("-A", "acct"),
        ("-q", "acct-qos"),
        ("-N", "1"),
    ):
        assert args[args.index(option) + 1] == value
    assert "--exclusive" in args and args[args.index("--gpus-per-node") + 1] == "8"
    # The pod stops the step at 90 minutes; the job's own limit is a little past it.
    assert args[args.index("-t") + 1] == "1:45:00"
    assert (spur.directory / "jobid").read_text().strip() == "41"
    # The model key is in a file only its owner reads, and never on a command line.
    assert stat.S_IMODE((spur.directory / "env").stat().st_mode) == 0o600
    assert MODEL_KEY in (spur.directory / "env").read_text()
    assert MODEL_KEY not in (spur.fake / "submit.args").read_text() + (spur.directory / "job.sh").read_text()
    # The login node's key is pinned, and the private key is given as a file.
    ssh = (spur.fake / "ssh.args").read_text()
    assert "StrictHostKeyChecking=yes" in ssh and "bot@login.example" in ssh and "ssh-secret" not in ssh
    with pytest.raises(ValueError, match="exists"):
        submit(spur, tmp_path)


def test_the_job_runs_the_step_in_the_image_and_its_output_is_collected(spur, tmp_path):
    submit(spur, tmp_path)
    assert spur.status("shp-5-b1")[0] == {"name": "shp-5-b1", "phase": "Pending", "message": "Priority"}
    (spur.fake / "queue").write_text("RUNNING|None\n")
    assert spur.status("shp-5-b1")[0] == {"name": "shp-5-b1", "phase": "Running"}
    run_job(spur)
    docker = (spur.fake / "docker.args").read_text().split("\n")
    assert "registry/image@sha256:abc" in docker and "/dev/kfd" in docker
    status, _ = spur.status("shp-5-b1")
    assert status["exit_code"] == 0 and status["output"] == ["hi"]
    collected = spur.collect("shp-5-b1", tmp_path / "returned")
    assert collected["exit_code"] == 0 and collected["files"] == ["seen", "specs.json"]
    assert (tmp_path / "returned/seen").read_text() == f"K={MODEL_KEY}\n"
    assert (tmp_path / "returned/specs.json").read_text() == "[1]"


def test_a_job_that_ended_without_a_result_is_an_error_and_an_unknown_one_is_not(spur, tmp_path):
    assert spur.status("shp-5-b1")[0] == {"name": "shp-5-b1", "phase": "absent"}
    submit(spur, tmp_path)
    (spur.fake / "queue").unlink()
    # Neither queued nor in the history: the scheduler did not answer, which ends nothing.
    status, _ = spur.status("shp-5-b1")
    assert status["phase"] == "Unknown" and "error" not in status
    (spur.fake / "history").write_text("TIMEOUT\n")
    status, _ = spur.status("shp-5-b1")
    assert status["phase"] == "Timeout" and "TIMEOUT" in status["error"]


def test_a_submit_spur_refuses_says_why_and_leaves_nothing(spur, tmp_path):
    (spur.fake / "refuse").write_text("error: QOSMaxJobsPerUserLimit\n")
    with pytest.raises(RuntimeError, match="QOSMaxJobsPerUserLimit"):
        submit(spur, tmp_path)
    assert not spur.directory.exists()
    (spur.fake / "refuse").unlink()
    (spur.fake / "unreachable").touch()
    with pytest.raises(RuntimeError, match="login node"):
        submit(spur, tmp_path)


def test_delete_cancels_the_job_and_removes_what_it_held(spur, tmp_path):
    submit(spur, tmp_path)
    assert spur.delete("shp-5-b1") == {"name": "shp-5-b1", "phase": "absent"}
    assert (spur.fake / "cancelled").read_text().split() == ["41"] and not spur.directory.exists()
    assert spur.delete("shp-5-b1") == {"name": "shp-5-b1", "phase": "absent"}


def test_a_missing_key_and_an_unpinned_login_node_are_refused(spur, monkeypatch):
    for name in ("SHEPHERD_SPUR_SSH_KEY", "SHEPHERD_SPUR_KNOWN_HOSTS", "SHEPHERD_SPUR_LOGIN"):
        with monkeypatch.context() as patch:
            patch.setenv(name, " ")
            with pytest.raises(ValueError, match=name):
                spur.module.Spur(spur.config)


def test_the_committed_policy_names_an_executor_and_what_it_reads():
    import yaml

    execution = yaml.safe_load((SCRIPTS.parents[1] / "policy.yaml").read_text())["execution"]
    assert execution["executor"] in ("safe", "spur")
    settings = execution["spur"]
    assert {"root", "partition", "account", "qos", "gpus_per_node", "queue_minutes"} <= set(settings)
    # No host and no user name: they are the repository's variables.
    assert "@" not in str(settings) and "host" not in settings
