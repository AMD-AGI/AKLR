import importlib.util
import json
import os
import stat
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"
KEY = (
    "-----BEGIN OPENSSH PRIVATE " + "KEY-----\nspur-key-0123456789\n-----END OPENSSH PRIVATE " + "KEY-----\n"
)
IMAGE = "registry/image:tag@sha256:" + "a" * 64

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


def batch(name="shp-5-b1-900-1", **more):
    payload = {
        "name": name,
        "request": "shp-r5",
        "image": IMAGE,
        "entry": "exec bash entrypoint.sh",
        "env": {"MAIN_SHA": "c" * 40, "SHEPHERD_MODEL_SECRET": "shepherd-model"},
        "model_secret": "shepherd-model",
    }
    return payload | more


def node(**more):
    payload = {
        "account": "team",
        "qos": "team-qos",
        "partition": "gpus",
        "resources": {"cpus": 64, "memory": "512G", "gpus": "mi355x:8"},
        "minutes": 370,
        "pending_minutes": 75,
        "idle_minutes": 30,
    }
    return payload | more


def test_a_batch_waits_in_its_requests_queue_and_the_request_holds_one_node(cluster):
    spur = cluster.spur
    assert spur.state("shp-5-b1-900-1") is None and spur.state("shp-r5") is None
    spur.create(batch())
    assert spur.state("shp-5-b1-900-1") == {"phase": "Lost", "message": "no node"}
    with pytest.raises(ValueError, match="exists"):
        spur.create(batch())
    assert spur.node("shp-r5", node()) == {"job": "100", "new": True}
    assert spur.state("shp-5-b1-900-1") == {"phase": "Pending", "message": "Priority"}
    assert spur.node("shp-r5", node()) == {"job": "100", "new": False}
    spur.create(batch("shp-5-b2-900-1"))
    assert len(cluster.jobs()) == 1
    assert (cluster.home / ".shepherd/requests/shp-r5/queue").read_text().split() == [
        "shp-5-b1-900-1",
        "shp-5-b2-900-1",
    ]

    cluster.becomes("RUNNING")
    request, folder = (
        cluster.home / ".shepherd/requests/shp-r5",
        cluster.home / ".shepherd/batches/shp-5-b1-900-1",
    )
    (request / "host").write_text("node-7\n")
    (folder / "started").write_text("node-7\n")
    assert spur.state("shp-r5") == {"phase": "Running", "message": "", "host": "node-7"}
    state = spur.state("shp-5-b1-900-1")
    assert state == {"phase": "Running", "message": "", "host": "node-7"}
    assert spur.state("shp-5-b2-900-1") == {"phase": "Pending", "message": "waits for shp-5-b1-900-1"}
    (folder / "job.log").write_text("".join(f"line {n}\n" for n in range(10)))
    assert spur.log("shp-5-b1-900-1", state, 3) == ["line 7", "line 8", "line 9"]
    (folder / "exit").write_text("0\n")
    assert spur.state("shp-5-b1-900-1")["phase"] == "Succeeded"
    (folder / "exit").write_text("3\n")
    assert spur.state("shp-5-b1-900-1") == {"phase": "Failed", "message": "its container ended with 3"}

    spur.delete("shp-5-b1-900-1")
    assert spur.state("shp-5-b1-900-1") is None and not folder.exists()
    assert cluster.jobs()["100"]["state"] == "RUNNING"
    spur.delete("shp-5-b1-900-1")


def test_a_node_is_one_spur_job_of_a_whole_node_that_holds_no_key(cluster):
    cluster.spur.create(batch())
    cluster.spur.node("shp-r5", node())
    request = cluster.home / ".shepherd/requests/shp-r5"
    folder = cluster.home / ".shepherd/batches/shp-5-b1-900-1"
    (submitted,) = cluster.jobs().values()
    arguments = submitted["arguments"]

    def option(flag):
        return arguments[arguments.index(flag) + 1]

    assert (option("-A"), option("-q"), option("-p"), option("-N")) == ("team", "team-qos", "gpus", "1")
    assert (option("-c"), option("--mem"), option("-t")) == ("64", "512G", "6:10:00")
    assert "--gpus-per-node=mi355x:8" in arguments and "--requeue" not in arguments
    assert option("-J") == "shp-r5"
    wait = datetime.fromisoformat(option("--deadline").replace("Z", "+00:00")) - datetime.now(timezone.utc)
    assert timedelta(minutes=74) < wait <= timedelta(minutes=75)
    assert option("--output") == str(request / "node.log") and "--export=NONE" in arguments

    script = (folder / "job.sh").read_text()
    assert IMAGE in script and "--device /dev/kfd" in script and "docker rm -f shp-5-b1-900-1" in script
    assert f"{cluster.home}/.shepherd/secrets/shepherd-model:/etc/secrets/shepherd-model:ro" in script
    assert f"{request}/work:/root/shepherd" in script
    assert (folder / "entry.sh").read_text() == "exec bash entrypoint.sh"
    assert (folder / "env").read_text().splitlines() == [
        "MAIN_SHA=" + "c" * 40,
        "SHEPHERD_MODEL_SECRET=shepherd-model",
    ]
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700 and stat.S_IMODE(request.stat().st_mode) == 0o700
    assert not any("model-key" in path.read_text() for path in folder.iterdir())


@pytest.mark.parametrize(
    ("state", "reason", "phase"),
    [
        ("COMPLETED", "", {"phase": "Lost", "message": "COMPLETED"}),
        ("CANCELLED", "", {"phase": "Lost", "message": "CANCELLED"}),
        ("TIMEOUT", "", {"phase": "Lost", "message": "TIMEOUT"}),
        ("NODE_FAIL", "", {"phase": "Lost", "message": "NODE_FAIL"}),
        ("PENDING", "QOSGrpNodeLimit", {"phase": "Pending", "message": "QOSGrpNodeLimit"}),
    ],
)
def test_a_batch_no_node_holds_says_how_its_node_ended(cluster, state, reason, phase):
    cluster.spur.create(batch())
    cluster.spur.node("shp-r5", node())
    cluster.becomes(state, reason)
    assert cluster.spur.state("shp-5-b1-900-1") == phase


def run_node(cluster, **environment):
    import subprocess

    bin = cluster.home.parent / "node-bin"
    bin.mkdir(exist_ok=True)
    (bin / "docker").write_text(
        '#!/bin/bash\n[[ $1 == run ]] || exit 0\nname=$(echo "$@" | sed "s/.*--name \\([^ ]*\\).*/\\1/")\n'
        'echo "ran $name"\necho "$name" >> "$FAKE/ran"\neval "$DOCKER"\n'
    )
    (bin / "sleep").write_text("#!/bin/bash\nexit 0\n")
    (bin / "hostname").write_text("#!/bin/bash\necho node-7\n")
    for path in bin.iterdir():
        path.chmod(0o755)
    return subprocess.run(
        ["bash", str(cluster.home / ".shepherd/requests/shp-r5/node.sh")],
        env={
            "PATH": f"{bin}:/usr/bin:/bin",
            "FAKE": os.environ["FAKE"],
            "HOME": str(cluster.home),
            **environment,
        },
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_the_node_runs_the_queue_in_order_then_leaves_once_idle(cluster):
    spur = cluster.spur
    for name in ("shp-5-b1-900-1", "shp-5-b2-900-1"):
        spur.create(batch(name))
    spur.node("shp-r5", node())
    spur.create(batch("shp-5-b3-900-1"))
    spur.delete("shp-5-b2-900-1")
    done = run_node(cluster, DOCKER="[[ $name == shp-5-b3-900-1 ]] && exit 4; exit 0")
    assert done.returncode == 0, done.stderr
    fake = Path(os.environ["FAKE"])
    assert (fake / "ran").read_text().split() == ["shp-5-b1-900-1", "shp-5-b3-900-1"]
    batches = cluster.home / ".shepherd/batches"
    assert (batches / "shp-5-b1-900-1/exit").read_text().strip() == "0"
    assert (batches / "shp-5-b3-900-1/exit").read_text().strip() == "4"
    assert (batches / "shp-5-b1-900-1/started").read_text() == "node-7\n"
    assert "ran shp-5-b1-900-1" in (batches / "shp-5-b1-900-1/job.log").read_text()
    cluster.becomes("RUNNING")
    assert spur.state("shp-5-b3-900-1") == {"phase": "Failed", "message": "its container ended with 4"}


def test_a_batch_its_node_left_unfinished_is_run_again_by_the_requests_next_node(cluster):
    spur = cluster.spur
    spur.create(batch())
    spur.node("shp-r5", node())
    done = run_node(cluster, DOCKER="kill -TERM $(ps -o ppid= -p $PPID); /bin/sleep 1; exit 0")
    assert done.returncode == 143
    folder = cluster.home / ".shepherd/batches/shp-5-b1-900-1"
    assert not (folder / "exit").exists()
    cluster.becomes("TIMEOUT")
    assert spur.state("shp-5-b1-900-1") == {"phase": "Lost", "message": "TIMEOUT"}
    assert spur.node("shp-r5", node()) == {"job": "101", "new": True}
    assert spur.state("shp-5-b1-900-1") == {"phase": "Pending", "message": "Priority"}
    done = run_node(cluster, DOCKER="exit 0")
    assert done.returncode == 0 and (folder / "exit").read_text().strip() == "0"
    assert (folder / "started").read_text() == "node-7\nnode-7\n"


def test_what_a_batch_printed_on_a_node_it_lost_is_kept_apart_from_what_its_next_node_prints(cluster):
    spur = cluster.spur
    spur.create(batch())
    spur.node("shp-r5", node())
    killed = (
        "echo SHEPHERD_ERROR the node went away; kill -TERM $(ps -o ppid= -p $PPID); /bin/sleep 1; exit 0"
    )
    assert run_node(cluster, DOCKER=killed).returncode == 143
    folder = cluster.home / ".shepherd/batches/shp-5-b1-900-1"
    assert "SHEPHERD_ERROR the node went away" in (folder / "job.log").read_text()
    cluster.becomes("TIMEOUT")
    spur.node("shp-r5", node())
    cluster.becomes("RUNNING")
    assert spur.state("shp-5-b1-900-1")["phase"] == "Running"
    assert spur.log("shp-5-b1-900-1", spur.state("shp-5-b1-900-1"), 50) == []
    assert run_node(cluster, DOCKER="exit 0").returncode == 0
    printed = spur.log("shp-5-b1-900-1", spur.state("shp-5-b1-900-1"), 50)
    assert printed == ["ran shp-5-b1-900-1"]
    assert "SHEPHERD_ERROR the node went away" in (folder / "job.log.1").read_text()
    spur.create(batch("shp-5-b2-900-1"))
    cluster.becomes("TIMEOUT")
    spur.node("shp-r5", node())
    assert spur.log("shp-5-b1-900-1", {}, 50) == ["ran shp-5-b1-900-1"]
    (folder / "job.log").write_text("step\rSHEPHERD_ERROR quoted\nlast\n")
    assert spur.log("shp-5-b1-900-1", {}, 50) == ["step\rSHEPHERD_ERROR quoted", "last"]


def test_a_request_gives_its_node_up_and_is_dropped_with_what_it_wrote(cluster):
    spur = cluster.spur
    spur.create(batch())
    spur.node("shp-r5", node())
    cluster.becomes("RUNNING")
    request = cluster.home / ".shepherd/requests/shp-r5"
    (request / "work/runs").mkdir(parents=True)
    spur.release("shp-r5")
    assert cluster.jobs()["100"]["state"] == "CANCELLED"
    assert (request / "work/runs").is_dir()
    assert spur.state("shp-5-b1-900-1") == {"phase": "Lost", "message": "no node"}
    assert spur.node("shp-r5", node()) == {"job": "101", "new": True}
    spur.drop("shp-r5")
    assert not request.exists() and spur.state("shp-5-b1-900-1") is None and spur.state("shp-r5") is None
    spur.release("shp-r5")
    spur.drop("shp-r5")


def test_a_node_spur_never_shows_is_lost_once_it_had_time_to_appear(cluster):
    spur = cluster.spur
    spur.create(batch())
    spur.node("shp-r5", node())
    (Path(os.environ["FAKE"]) / "jobs.json").write_text("{}")
    assert spur.state("shp-5-b1-900-1")["phase"] == "Pending"
    number = cluster.home / ".shepherd/requests/shp-r5/job.id"
    old = number.stat().st_mtime - 3600
    os.utime(number, (old, old))
    assert spur.state("shp-5-b1-900-1") == {"phase": "Lost", "message": "UNKNOWN"}
    assert spur.node("shp-r5", node())["new"] is True


def test_nodes_the_clusters_user_names_are_left_out_of_every_job(cluster):
    cluster.spur.create(batch())
    cluster.spur.node("shp-r5", node())
    assert "-x" not in next(iter(cluster.jobs().values()))["arguments"]
    (cluster.home / ".shepherd/exclude").write_text("node-180,node-[7-9]\n")
    cluster.spur.create(batch("shp-6-b1-901-1", request="shp-r6"))
    cluster.spur.node("shp-r6", node())
    arguments = cluster.jobs()["101"]["arguments"]
    assert arguments[arguments.index("-x") + 1] == "node-180,node-[7-9]"
    (cluster.home / ".shepherd/exclude").write_text("node-180 --wrap evil\n")
    cluster.spur.create(batch("shp-7-b1-902-1", request="shp-r7"))
    with pytest.raises(ValueError, match="exclude"):
        cluster.spur.node("shp-r7", node())
    assert len(cluster.jobs()) == 2


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"model_secret": "another"}, "no secret another"),
        ({"model_secret": "shepherd:model"}, "not a word"),
        ({"image": "registry/image:tag"}, "digest"),
        ({"name": "shp-5; rm -rf ~"}, "name"),
        ({"request": "shp-5-b1-900-1"}, "request"),
        ({"env": {"MAIN_SHA": "one\ntwo"}}, "env"),
    ],
)
def test_a_batch_the_gate_refuses_is_not_queued(cluster, change, why):
    with pytest.raises(ValueError, match=why):
        cluster.spur.create(batch(**change))
    for kept in ("batches", "requests"):
        folder = cluster.home / ".shepherd" / kept
        assert not folder.exists() or not list(folder.iterdir())


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"account": "team --wrap evil"}, "account"),
        ({"minutes": "many"}, "numbers"),
        ({"idle_minutes": 0}, "numbers"),
    ],
)
def test_a_node_the_gate_refuses_is_not_submitted(cluster, change, why):
    cluster.spur.create(batch())
    with pytest.raises(ValueError, match=why):
        cluster.spur.node("shp-r5", node(**change))
    assert not (Path(os.environ["FAKE"]) / "jobs.json").exists()


def test_the_key_is_a_file_of_the_call_alone_and_never_part_of_an_error(cluster, tmp_path):
    cluster.spur.create(batch())
    call = cluster.calls()[-1]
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

    for command in (
        "bash -i",
        "state ../../etc",
        "log shp-5-b1-900-1 many",
        "log shp-5-b1-900-1 \u0663",
        "create",
    ):
        done = subprocess.run(
            [sys.executable, SCRIPTS / "spur_gate.py"],
            env={"PATH": os.environ["PATH"], "HOME": str(cluster.home), "SSH_ORIGINAL_COMMAND": command},
            capture_output=True,
            text=True,
            input="",
        )
        assert done.returncode == 2 and done.stdout == "", command
