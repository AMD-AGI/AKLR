"""Exercise spur.py and spur_gate.py together: a fake `ssh` runs the gate on this host, over fake `spur` and `squeue`."""

import importlib.util
import json
import os
import stat
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"
KEY = "-----BEGIN OPENSSH PRIVATE KEY-----\nspur-key-0123456789\n-----END OPENSSH PRIVATE KEY-----\n"
IMAGE = "registry/image:tag@sha256:" + "a" * 64

# The login node's `ssh` end. `forced`: the key's forced command is the gate, whatever the client asked for.
# `shell`: a login node whose own ForceCommand overrides the key's hands what was asked to the user's shell.
SSH = """#!{python}
import json, os, stat, subprocess, sys
arguments = sys.argv[1:]
key = arguments[arguments.index("-i") + 1]
seen = {{"arguments": arguments, "key": open(key).read(), "mode": stat.S_IMODE(os.stat(key).st_mode)}}
with open(os.environ["FAKE"] + "/ssh.jsonl", "a") as calls:
    calls.write(json.dumps(seen) + "\\n")
if os.path.exists(os.environ["FAKE"] + "/unreachable"):
    sys.exit(255)
command = " ".join(arguments[arguments.index("--") + 1:])
environment = {{"PATH": os.environ["FAKE"] + "/bin:/usr/bin:/bin", "HOME": os.environ["FAKE"] + "/home",
               "FAKE": os.environ["FAKE"], "SSH_ORIGINAL_COMMAND": command}}
if os.environ["LOGIN_NODE"] == "forced":
    sys.exit(subprocess.run([sys.executable, "{gate}"], env=environment).returncode)
sys.exit(subprocess.run(["sh", "-c", command], env=environment, cwd=environment["HOME"]).returncode)
"""

# `spur submit|cancel|history` and `squeue`, over jobs.json: {{id: {{"name", "state", "reason", "arguments"}}}}.
SPUR = """#!{python}
import json, os, sys
path = os.environ["FAKE"] + "/jobs.json"
jobs = json.load(open(path)) if os.path.exists(path) else {{}}
tool, arguments = os.path.basename(sys.argv[0]), sys.argv[1:]
if tool == "squeue":
    job = jobs.get(arguments[arguments.index("-j") + 1])
    if job and job["state"] in ("PENDING", "RUNNING"):
        print(job["state"] + "|" + job["reason"])
elif arguments[0] == "submit":
    number = str(100 + len(jobs))
    name = arguments[arguments.index("-J") + 1]
    jobs[number] = {{"name": name, "state": "PENDING", "reason": "Priority", "arguments": arguments}}
    print(number)
elif arguments[0] == "cancel":
    jobs[arguments[1]]["state"] = "CANCELLED"
elif arguments[0] == "history":
    job = jobs.get(arguments[arguments.index("-j") + 1])
    if job:
        print(job["state"])
json.dump(jobs, open(path, "w"))
"""


@pytest.fixture(params=["forced", "shell"])
def cluster(tmp_path, monkeypatch, request):
    """A `Spur` whose `ssh` is the fake, and the login node's home and jobs behind it."""
    fake = tmp_path / "fake"
    (fake / "bin").mkdir(parents=True)
    secret = fake / "home/.shepherd/secrets/shepherd-model"
    secret.mkdir(parents=True)
    (secret / "ANTHROPIC_API_KEY").write_text("model-key")
    (secret / "ANTHROPIC_BASE_URL").write_text("https://gateway")
    client = tmp_path / "client"
    client.mkdir()
    for name, text in (("ssh", SSH), ("spur", SPUR), ("squeue", SPUR)):
        path = (client if name == "ssh" else fake / "bin") / name
        path.write_text(text.format(python=sys.executable, gate=SCRIPTS / "spur_gate.py"))
        path.chmod(0o755)
    monkeypatch.setenv("PATH", f"{client}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE", str(fake))
    monkeypatch.setenv("LOGIN_NODE", request.param)
    # Where README.md § Enable it has a person put the gate.
    (fake / "home/.shepherd/spur_gate.py").symlink_to(SCRIPTS / "spur_gate.py")
    (fake / "bin/python3").symlink_to(sys.executable)
    monkeypatch.setenv("SHEPHERD_SPUR_HOST", "someone@login.example")
    monkeypatch.setenv("SHEPHERD_SPUR_SSH_KEY", KEY)
    monkeypatch.setenv("SHEPHERD_SPUR_KNOWN_HOSTS", "login.example ssh-ed25519 AAAA")
    spec = importlib.util.spec_from_file_location("spur", SCRIPTS / "spur.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)

    class Cluster:
        spur, home = module.Spur(), fake / "home"

        def jobs(self):
            return json.loads((fake / "jobs.json").read_text())

        def becomes(self, state, reason=""):
            jobs = self.jobs()
            for job in jobs.values():
                job.update(state=state, reason=reason)
            (fake / "jobs.json").write_text(json.dumps(jobs))

        def calls(self):
            return [json.loads(line) for line in (fake / "ssh.jsonl").read_text().splitlines()]

        def unreachable(self):
            (fake / "unreachable").touch()

    return Cluster()


def job(name="shp-5-b1-900-1", **more):
    payload = {
        "name": name,
        "image": IMAGE,
        "entry": "exec bash entrypoint.sh",
        "env": {"MAIN_SHA": "c" * 40, "SHEPHERD_MODEL_SECRET": "shepherd-model"},
        "model_secret": "shepherd-model",
        "account": "team",
        "qos": "team-qos",
        "partition": "gpus",
        "resources": {"cpus": 64, "memory": "512G", "gpus": "mi355x:8"},
        "minutes": 370,
        "pending_minutes": 75,
    }
    return payload | more


def test_a_job_is_submitted_once_read_and_cancelled_until_spur_has_none(cluster):
    spur = cluster.spur
    assert spur.state("shp-5-b1-900-1") is None
    spur.create(job())
    assert spur.state("shp-5-b1-900-1") == {"phase": "Pending", "message": "Priority"}
    # A batch is never two jobs.
    with pytest.raises(ValueError, match="exists"):
        spur.create(job())
    assert len(cluster.jobs()) == 1

    cluster.becomes("RUNNING")
    state = spur.state("shp-5-b1-900-1")
    assert state == {"phase": "Running", "message": ""}
    folder = cluster.home / ".shepherd/batches/shp-5-b1-900-1"
    (folder / "job.log").write_text("".join(f"line {n}\n" for n in range(10)))
    assert spur.log("shp-5-b1-900-1", state, 3) == ["line 7", "line 8", "line 9"]

    spur.delete("shp-5-b1-900-1")
    assert cluster.jobs()["100"]["state"] == "CANCELLED"
    assert spur.state("shp-5-b1-900-1") is None and not folder.exists()
    # Deleting what spur has not is not an error: the job that releases runs whatever happened.
    spur.delete("shp-5-b1-900-1")


def test_the_job_runs_the_entry_in_the_image_on_a_whole_node_and_holds_no_key(cluster):
    cluster.spur.create(job())
    folder = cluster.home / ".shepherd/batches/shp-5-b1-900-1"
    (submitted,) = cluster.jobs().values()
    arguments = submitted["arguments"]

    def option(flag):
        return arguments[arguments.index(flag) + 1]

    assert (option("-A"), option("-q"), option("-p"), option("-N")) == ("team", "team-qos", "gpus", "1")
    assert (option("-c"), option("--mem"), option("-t")) == ("64", "512G", "6:10:00")
    assert "--gpus-per-node=mi355x:8" in arguments and "--requeue" not in arguments
    # A job nobody waits for any more does not start: spur cancels one still pending after its wait for a node.
    wait = datetime.fromisoformat(option("--deadline").replace("Z", "+00:00")) - datetime.now(timezone.utc)
    assert timedelta(minutes=74) < wait <= timedelta(minutes=75)
    # The job's log is the folder's, where `log` reads it; the job starts with none of the login shell's environment.
    assert option("--output") == str(folder / "job.log") and "--export=NONE" in arguments

    script = (folder / "job.sh").read_text()
    assert IMAGE in script and "--device /dev/kfd" in script and "docker rm -f shp-5-b1-900-1" in script
    # The model's access is a folder of the cluster's the container mounts read-only: no file of the job holds it.
    assert f"{cluster.home}/.shepherd/secrets/shepherd-model:/etc/secrets/shepherd-model:ro" in script
    assert (folder / "entry.sh").read_text() == "exec bash entrypoint.sh"
    assert (folder / "env").read_text().splitlines() == [
        "MAIN_SHA=" + "c" * 40,
        "SHEPHERD_MODEL_SECRET=shepherd-model",
    ]
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert not any("model-key" in path.read_text() for path in folder.iterdir())


@pytest.mark.parametrize(
    ("state", "reason", "phase"),
    [
        ("COMPLETED", "", {"phase": "Succeeded", "message": ""}),
        ("CANCELLED", "", {"phase": "Stopped", "message": ""}),
        ("TIMEOUT", "", {"phase": "Failed", "message": "TIMEOUT"}),
        ("NODE_FAIL", "", {"phase": "Failed", "message": "NODE_FAIL"}),
        ("PENDING", "QOSGrpNodeLimit", {"phase": "Pending", "message": "QOSGrpNodeLimit"}),
    ],
)
def test_a_jobs_phase_is_its_queues_or_its_historys(cluster, state, reason, phase):
    cluster.spur.create(job())
    cluster.becomes(state, reason)
    assert cluster.spur.state("shp-5-b1-900-1") == phase


def test_nodes_the_clusters_user_names_are_left_out_of_every_job(cluster):
    cluster.spur.create(job())
    assert "-x" not in next(iter(cluster.jobs().values()))["arguments"]
    # A node that takes jobs and never starts them: whoever keeps the gate names it there, not the repository.
    (cluster.home / ".shepherd/exclude").write_text("node-180,node-[7-9]\n")
    cluster.spur.create(job("shp-5-b2-901-1"))
    arguments = cluster.jobs()["101"]["arguments"]
    assert arguments[arguments.index("-x") + 1] == "node-180,node-[7-9]"
    # What spur would read as anything but nodes submits no job.
    (cluster.home / ".shepherd/exclude").write_text("node-180 --wrap evil\n")
    with pytest.raises(ValueError, match="exclude"):
        cluster.spur.create(job("shp-5-b3-902-1"))
    assert len(cluster.jobs()) == 2


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"model_secret": "another"}, "no secret another"),
        ({"image": "registry/image:tag"}, "digest"),
        ({"name": "shp-5; rm -rf ~"}, "name"),
        ({"account": "team --wrap evil"}, "account"),
        ({"env": {"MAIN_SHA": "one\ntwo"}}, "env"),
    ],
)
def test_a_job_the_gate_refuses_is_not_submitted(cluster, change, why):
    with pytest.raises(ValueError, match=why):
        cluster.spur.create(job(**change))
    assert not (cluster.home / ".shepherd/batches").exists() or not list(
        (cluster.home / ".shepherd/batches").iterdir()
    )
    assert not (Path(os.environ["FAKE"]) / "jobs.json").exists()


def test_the_key_is_a_file_of_the_call_alone_and_never_part_of_an_error(cluster, tmp_path):
    cluster.spur.create(job())
    call = cluster.calls()[-1]
    # ssh reads a key only from a file nobody else reads; the host's own key is checked against the variable.
    assert call["key"] == KEY and call["mode"] == 0o600
    arguments = call["arguments"]
    assert "spur-key" not in json.dumps(arguments) and "StrictHostKeyChecking=yes" in arguments
    assert "someone@login.example" in arguments
    assert not os.path.exists(arguments[arguments.index("-i") + 1])

    cluster.unreachable()
    with pytest.raises(RuntimeError) as error:
        cluster.spur.state("shp-5-b1-900-1")
    assert "spur-key" not in str(error.value) and "255" in str(error.value)


def test_without_its_key_or_its_host_there_is_no_spur(monkeypatch, cluster):
    monkeypatch.delenv("SHEPHERD_SPUR_SSH_KEY")
    with pytest.raises(ValueError, match="SHEPHERD_SPUR_SSH_KEY"):
        type(cluster.spur)()


def test_the_gate_does_nothing_but_its_own_commands(cluster, monkeypatch):
    import subprocess

    for command in ("bash -i", "state ../../etc", "log shp-5-b1-900-1 many", "create"):
        done = subprocess.run(
            [sys.executable, SCRIPTS / "spur_gate.py"],
            env={"PATH": os.environ["PATH"], "HOME": str(cluster.home), "SSH_ORIGINAL_COMMAND": command},
            capture_output=True,
            text=True,
            input="",
        )
        assert done.returncode == 2 and done.stdout == "", command
