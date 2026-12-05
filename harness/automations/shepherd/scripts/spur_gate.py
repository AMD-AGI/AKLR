#!/usr/bin/env python3
"""The login node's end of spur.py: the one program the shepherd's SSH key may run there.

A person installs it once, as README.md § Enable it says: this file at `~/.shepherd/spur_gate.py`, and the key's
line in `~/.ssh/authorized_keys` as `command="python3 $HOME/.shepherd/spur_gate.py",restrict <public key>`.
sshd then runs this for the key whatever it asked, and hands what it asked in `SSH_ORIGINAL_COMMAND`. A login
node whose own `ForceCommand` overrides the key's runs what the key asked instead, so spur.py always asks for
this program by its path, `python3 .shepherd/spur_gate.py <command>`, and the commands are the same either way
(README.md says what holds the key to this program on such a node, and what does not).

A request holds one node at a time, a spur job, and its batches run on it one after another. A request's name is
`shp-r<issue>`, a batch's any other `shp-...`:

    create <batch>         puts the batch of the JSON on stdin (shepherd.py's `payload`) in its request's queue, once per name
    state <batch>          `{"phase", "message"}` of the batch, or `null` when there is none
    log <batch> <lines>    `{"logs": [...]}`, the end of the batch's log
    delete <batch>         ends the batch, running or queued, and removes its folder
    node <request>         submits the request's node from the JSON on stdin (shepherd.py's `node_payload`), unless it has one
    state <request>        `{"phase", "message", "host"}` of the request's node, or `null` when it never had one
    release <request>      cancels the request's node; its batches and what they wrote stay
    drop <request>         cancels the node and removes the request's folder and its batches'

A batch is a folder, `~/.shepherd/batches/<name>/`: `job.sh` (the image, with the node's GPUs, the folder's `env`
and `entry.sh`, the model's secret read-only and the request's work folder), `job.log`, `started` (a line per
node that began it) and `exit` (how its container ended). A request is a folder, `~/.shepherd/requests/<name>/`:
`queue` (its batches, in order), `node.sh` (what spur runs on the node: each queued batch that has no `exit`,
then nothing until a batch comes or `idle_minutes` pass), `job.id`, `node.log` and `work/`, which every batch's
container mounts at `/root/shepherd`. The home is shared with the nodes, so a batch a node left unfinished (its
time limit) is run again by the request's next node, over what the first wrote in `work/`.

A batch's phase is `Pending` (its node waits, or a batch before it runs), `Running`, `Succeeded`, `Failed`
(the container's exit code), `Stopped` (deleted while it ran) or `Lost`: no node holds it, and the message is
how the node ended (`TIMEOUT`, `COMPLETED` when it left idle, `NODE_FAIL`, ...) or `no node`.

The model's secret is a folder a person keeps, `~/.shepherd/secrets/<model_secret>/`, with the files
`ANTHROPIC_API_KEY` and `ANTHROPIC_BASE_URL`: no file of a job holds a key. `~/.shepherd/exclude`, when a person
keeps one, is the nodes no job is given (`spur submit -x`): one that takes jobs and never starts them. Whatever
is not one of the commands, well formed, ends with 2 and does nothing.
"""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path.home() / ".shepherd"
# How spur.py asks for this program: what it asked begins with it where sshd ran it as the key's forced command.
ASKED = ["python3", ".shepherd/spur_gate.py"]
NAME = re.compile(r"shp-[0-9a-z-]{1,80}")
REQUEST = re.compile(r"shp-r[0-9]{1,9}")
WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,80}")
IMAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:-]*@sha256:[0-9a-f]{64}")
NODES = re.compile(r"[A-Za-z0-9][A-Za-z0-9,\[\]-]{0,400}")
VARIABLE = re.compile(r"[A-Z][A-Z0-9_]*")
# spur's states of a job that waits or runs; any other is over.
PHASES = {"PENDING": "Pending", "CONFIGURING": "Running", "RUNNING": "Running", "COMPLETING": "Running"}
# The container runs as root, and what root makes on the shared home only root removes: before it ends, the
# container (entrypoint.sh, by SHEPHERD_OWNER) or this script gives the folders it made to the cluster's user.
JOB = """#!/bin/bash
# A shepherd batch: the worker's container, on the GPUs of its request's node. Whatever ends this ends the container.
own() {{ docker exec {name} find /root/shepherd -xdev -type d -uid 0 -exec chown {owner} {{}} + > /dev/null 2>&1; }}
stop() {{ own; docker rm -f {name} > /dev/null 2>&1; }}
trap 'stop; exit 143' TERM INT
trap stop EXIT
docker run --rm --name {name} --device /dev/kfd --device /dev/dri --group-add video --group-add render \\
  --security-opt seccomp=unconfined --shm-size 64g --network host --env-file {folder}/env \\
  -e SHEPHERD_OWNER={owner} -v {secret}:/etc/secrets/{model_secret}:ro -v {folder}/entry.sh:/entry.sh:ro \\
  -v {work}:/root/shepherd {image} bash /entry.sh &
wait $!
"""
NODE = """#!/bin/bash
# A shepherd request's node: its queued batches, one after another, each the batch's own job.sh. A batch is
# over once it has an `exit`; one this job is ended in (its time limit) has none, and the request's next node
# runs it again. With nothing queued for {idle} seconds the job ends, and the node is free.
cd {request} || exit 1
hostname > host
current=
stop() {{ [[ -n $current ]] && kill -TERM "$current" 2> /dev/null && wait "$current"; }}
trap 'stop; exit 143' TERM INT
idle=0
while (( idle < {idle} )); do
  next=
  while read -r name; do
    if [[ -d {batches}/$name && ! -e {batches}/$name/exit ]]; then next=$name; break; fi
  done < queue
  if [[ -z $next ]]; then sleep 10; idle=$(( idle + 10 )); continue; fi
  idle=0 b={batches}/$next
  hostname >> "$b/started"
  /bin/bash "$b/job.sh" >> "$b/job.log" 2>&1 &
  current=$!
  while kill -0 "$current" 2> /dev/null; do
    # The gate's `delete` of a batch that runs.
    [[ -e $b/cancel ]] && kill -TERM "$current" 2> /dev/null
    sleep 5
  done
  wait "$current"; echo $? > "$b/exit.new"; mv "$b/exit.new" "$b/exit"
  current=
done
"""


class Refused(Exception):
    pass


def run(*command):
    return subprocess.run(command, capture_output=True, text=True, timeout=120)


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def word(name, value):
    if not isinstance(value, str) or not WORD.fullmatch(value):
        raise Refused(f"{name} is not a word spur takes")
    return value


def node_state(request):
    """spur's word on the request's node: `(state, reason)`, or `None` when the request never had one."""
    number = read(request / "job.id")
    if not number:
        return None
    queued = run("squeue", "-h", "-j", number, "-o", "%T|%r").stdout.strip()
    if queued:
        status, _, reason = queued.splitlines()[0].partition("|")
        return status, reason.strip()
    ended = run("spur", "history", "-j", number, "-o", "State", "-n").stdout.split()
    # A job spur does not show yet is one it has just taken.
    return (ended[0].rstrip("+"), "") if ended else ("PENDING", "spur does not show the job yet")


def state(folder):
    """A batch's."""
    if not folder.is_dir():
        return None
    code = read(folder / "exit")
    if code:
        if (folder / "cancel").exists():
            return {"phase": "Stopped", "message": ""}
        if code == "0":
            return {"phase": "Succeeded", "message": ""}
        return {"phase": "Failed", "message": f"its container ended with {code}"}
    request = ROOT / "requests" / read(folder / "request")
    node = node_state(request)
    if node is None:
        return {"phase": "Lost", "message": "no node"}
    status, reason = node
    if status not in PHASES:
        return {"phase": "Lost", "message": status}
    if PHASES[status] == "Pending":
        return {"phase": "Pending", "message": reason}
    for name in read(request / "queue").split():
        other = ROOT / "batches" / name
        if name == folder.name:
            return {"phase": "Running", "message": "", "host": read(request / "host")}
        if other.is_dir() and not (other / "exit").exists():
            return {"phase": "Pending", "message": f"waits for {name}"}
    return {"phase": "Lost", "message": "not in its request's queue"}


def request_state(request):
    node = node_state(request)
    if node is None:
        return None
    status, reason = node
    if status not in PHASES:
        return {"phase": "Over", "message": status, "host": read(request / "host")}
    pending = PHASES[status] == "Pending"
    return {
        "phase": PHASES[status],
        "message": reason if pending else "",
        "host": "" if pending else read(request / "host"),
    }


def create(folder, payload):
    if not isinstance(payload, dict) or payload.get("name") != folder.name:
        raise Refused("the batch's name is not the command's")
    key = payload.get("request")
    if not isinstance(key, str) or not REQUEST.fullmatch(key) or REQUEST.fullmatch(folder.name):
        raise Refused("the batch's request is shp-r<issue>, and a batch is not named as one")
    image = payload.get("image")
    if not isinstance(image, str) or not IMAGE.fullmatch(image):
        raise Refused("the image is not pinned by digest")
    environment = payload.get("env")
    if not isinstance(environment, dict) or not all(
        VARIABLE.fullmatch(name) and isinstance(value, str) and "\n" not in value and "\r" not in value
        for name, value in environment.items()
    ):
        raise Refused("env is names and one-line values")
    entry = payload.get("entry")
    if not isinstance(entry, str) or not entry:
        raise Refused("the batch has no entry")
    model_secret = word("model_secret", payload.get("model_secret"))
    secret = ROOT / "secrets" / model_secret
    if not all((secret / name).is_file() for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL")):
        raise Refused(
            f"the cluster has no secret {model_secret} with ANTHROPIC_API_KEY and ANTHROPIC_BASE_URL"
        )

    request = ROOT / "requests" / key
    folder.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        folder.mkdir(mode=0o700)
    except FileExistsError:
        raise Refused(f"the batch {folder.name} exists") from None
    try:
        request.parent.mkdir(mode=0o700, exist_ok=True)
        request.mkdir(mode=0o700, exist_ok=True)
        (request / "work").mkdir(exist_ok=True)
        (folder / "request").write_text(key + "\n")
        (folder / "env").write_text("".join(f"{name}={value}\n" for name, value in environment.items()))
        (folder / "entry.sh").write_text(entry)
        (folder / "job.sh").write_text(
            JOB.format(
                name=folder.name,
                folder=folder,
                secret=secret,
                model_secret=model_secret,
                image=image,
                work=request / "work",
                owner=f"{os.getuid()}:{os.getgid()}",
            )  # fmt: skip
        )
        # One short write: the node reads the queue while batches are added.
        with open(request / "queue", "a") as queue:
            queue.write(folder.name + "\n")
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return {}


def node(request, payload):
    if not isinstance(payload, dict):
        raise Refused("the node is not a JSON object")
    account, qos, partition = (word(name, payload.get(name)) for name in ("account", "qos", "partition"))
    resources = payload.get("resources") or {}
    memory, gpus = (
        word("resources.memory", resources.get("memory")),
        word("resources.gpus", resources.get("gpus")),
    )
    numbers = (
        resources.get("cpus"),
        *(payload.get(name) for name in ("minutes", "pending_minutes", "idle_minutes")),
    )
    if not all(
        isinstance(value, int) and not isinstance(value, bool) and 0 < value < 100000 for value in numbers
    ):
        raise Refused("resources.cpus, minutes, pending_minutes and idle_minutes are numbers")
    cpus, minutes, pending, idle = numbers
    try:
        excluded = (ROOT / "exclude").read_text().strip()
    except OSError:
        excluded = ""
    if excluded and not NODES.fullmatch(excluded):
        raise Refused("the cluster's exclude file is not a list of nodes")
    if not (request / "queue").is_file():
        raise Refused(f"the request {request.name} has no batch")
    held = node_state(request)
    if held and held[0] in PHASES:
        return {"job": read(request / "job.id"), "new": False}
    (request / "node.sh").write_text(
        NODE.format(
            request=shlex.quote(str(request)), batches=shlex.quote(str(ROOT / "batches")), idle=idle * 60
        )
    )
    # The job starts with none of the login shell's environment.
    wrap = f"exec env -i PATH=/usr/local/bin:/usr/bin:/bin HOME={shlex.quote(str(Path.home()))} "
    wrap += f"/usr/bin/bash {shlex.quote(str(request / 'node.sh'))}"
    # A node nobody waits for any more does not start: spur cancels one still pending then.
    last_start = datetime.now(timezone.utc) + timedelta(minutes=pending)
    submitted = run(
        "spur", "submit", "--parsable", "-A", account, "-q", qos, "-p", partition, "-N", "1",
        "-c", str(cpus), "--mem", memory, f"--gpus-per-node={gpus}", "-t", f"{minutes // 60}:{minutes % 60:02d}:00",
        "--deadline", last_start.strftime("%Y-%m-%dT%H:%M:%SZ"), *(("-x", excluded) if excluded else ()),
        "-J", request.name, "--export=NONE", "--chdir", str(request), "--output", str(request / "node.log"),
        "--wrap", wrap,
    )  # fmt: skip
    number = submitted.stdout.strip()
    if submitted.returncode or not number.isdigit():
        raise RuntimeError(
            f"spur did not take the job: {(submitted.stderr or submitted.stdout).strip()[-400:]}"
        )
    (request / "job.id").write_text(number + "\n")
    return {"job": number, "new": True}


def log(folder, lines):
    try:
        with open(folder / "job.log", errors="replace") as file:
            return {"logs": file.read().splitlines()[-lines:]}
    except OSError:  # Until the batch starts
        return {"logs": []}


def delete(folder):
    if not folder.is_dir():
        return {}
    if (state(folder) or {}).get("phase") == "Running" and (folder / "started").exists():
        # The node ends its container and records how: only then is its folder nobody's.
        (folder / "cancel").touch()
        # Minutes, not seconds: before it ends, the container hands its folders on the shared home over.
        for wait in (2, 5, 5, 10, 10, 15, 15, 30, 30, 30, 30, 30):
            if (folder / "exit").exists() or (state(folder) or {}).get("phase") != "Running":
                break
            time.sleep(wait)
        else:
            raise RuntimeError(f"{folder.name} still runs after its cancel")
    shutil.rmtree(folder)
    return {}


def release(request):
    number = read(request / "job.id")
    for wait in (0, 0.2, 2, 5, 10, 20, 30):
        time.sleep(wait)
        if not number or (node_state(request) or ("",))[0] not in PHASES:
            break
        run("spur", "cancel", number)
    else:
        raise RuntimeError(f"{request.name}'s node is still {node_state(request)[0]} after its cancel")
    return {}


def drop(request):
    if not request.is_dir():
        return {}
    release(request)
    for name in read(request / "queue").split():
        if NAME.fullmatch(name):
            shutil.rmtree(ROOT / "batches" / name, ignore_errors=True)
    # What a container left as root's stays where nothing reads it, for a person to remove.
    shutil.rmtree(request, ignore_errors=True)
    if request.exists():
        trash = ROOT / "trash"
        trash.mkdir(mode=0o700, exist_ok=True)
        request.rename(trash / f"{request.name}-{int(time.time())}")
    return {}


def main():
    command = sys.argv[1:]
    if not command:
        command = os.environ.get("SSH_ORIGINAL_COMMAND", "").split()
        command = command[len(ASKED) :] if command[: len(ASKED)] == ASKED else command
    usage = "the gate takes `create|state|log|delete <batch>` and `node|state|release|drop <request>`"
    try:
        if len(command) < 2 or not NAME.fullmatch(command[1]):
            raise Refused(f"{usage}, a name being shp-...")
        verb, name, more = command[0], command[1], command[2:]
        folder = ROOT / ("requests" if REQUEST.fullmatch(name) else "batches") / name
        batch = folder.parent.name == "batches"

        def payload():
            try:
                return json.loads(sys.stdin.read())
            except ValueError:
                raise Refused("what was sent is not JSON") from None

        if verb == "state" and not more:
            answer = state(folder) if batch else request_state(folder)
        elif verb == "create" and batch and not more:
            answer = create(folder, payload())
        elif verb == "log" and batch and len(more) == 1 and more[0].isdigit():
            answer = log(folder, int(more[0]))
        elif verb == "delete" and batch and not more:
            answer = delete(folder)
        elif verb == "node" and not batch and not more:
            answer = node(folder, payload())
        elif verb == "release" and not batch and not more:
            answer = release(folder)
        elif verb == "drop" and not batch and not more:
            answer = drop(folder)
        else:
            raise Refused(usage)
    except Refused as refusal:
        print(refusal, file=sys.stderr)
        return 2
    except (RuntimeError, OSError, subprocess.SubprocessError) as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps(answer))
    return 0


if __name__ == "__main__":
    sys.exit(main())
