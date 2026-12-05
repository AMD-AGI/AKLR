#!/usr/bin/env python3
"""The login node's end of spur.py: the one program the shepherd's SSH key may run there.

A person installs it once, as README.md § Enable it says: this file at `~/.shepherd/spur_gate.py`, and the key's
line in `~/.ssh/authorized_keys` as `command="python3 $HOME/.shepherd/spur_gate.py",restrict <public key>`.
sshd then runs this for the key whatever it asked, and hands what it asked in `SSH_ORIGINAL_COMMAND`. A login
node whose own `ForceCommand` overrides the key's runs what the key asked instead, so spur.py always asks for
this program by its path, `python3 .shepherd/spur_gate.py <command>`, and the commands are the same either way
(README.md says what holds the key to this program on such a node, and what does not):

    state <name>           `{"phase", "message"}` of the job, or `null` when there is none
    create <name>          submits the job of the JSON on stdin (shepherd.py's `payload`), once per name
    log <name> <lines>     `{"logs": [...]}`, the end of the job's log
    delete <name>          cancels the job and removes its folder

A job is a folder, `~/.shepherd/batches/<name>/`: `job.sh` (what spur runs on the node: the image, with the
node's GPUs, the folder's `env` and `entry.sh`, and the model's secret mounted read-only), `job.id` and
`job.log`. The model's secret is a folder a person keeps, `~/.shepherd/secrets/<model_secret>/`, with the files
`ANTHROPIC_API_KEY` and `ANTHROPIC_BASE_URL`: no file of a job holds a key. `~/.shepherd/exclude`, when a person
keeps one, is the nodes no job is given (`spur submit -x`): one that takes jobs and never starts them. Whatever is not one of the four
commands, well formed, ends with 2 and does nothing.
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
WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,80}")
IMAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:-]*@sha256:[0-9a-f]{64}")
NODES = re.compile(r"[A-Za-z0-9][A-Za-z0-9,\[\]-]{0,400}")
VARIABLE = re.compile(r"[A-Z][A-Z0-9_]*")
# spur's states of a job that waits or runs; any other is over.
PHASES = {"PENDING": "Pending", "CONFIGURING": "Running", "RUNNING": "Running", "COMPLETING": "Running"}
OVER = {"COMPLETED": "Succeeded", "CANCELLED": "Stopped"}
JOB = """#!/bin/bash
# A shepherd batch: the worker's container, on this node's GPUs. Whatever ends the job ends the container.
stop() {{ docker rm -f {name} > /dev/null 2>&1; }}
trap 'stop; exit 143' TERM INT
trap stop EXIT
docker run --rm --name {name} --device /dev/kfd --device /dev/dri --group-add video --group-add render \\
  --security-opt seccomp=unconfined --shm-size 64g --network host --env-file {folder}/env \\
  -v {secret}:/etc/secrets/{model_secret}:ro -v {folder}/entry.sh:/entry.sh:ro \\
  {image} bash /entry.sh &
wait $!
"""


class Refused(Exception):
    pass


def run(*command):
    return subprocess.run(command, capture_output=True, text=True, timeout=120)


def state(folder):
    if not folder.is_dir():
        return None
    try:
        number = (folder / "job.id").read_text().strip()
    except OSError:
        return {"phase": "Pending", "message": "the job is being submitted"}
    queued = run("squeue", "-h", "-j", number, "-o", "%T|%r").stdout.strip()
    if queued:
        status, _, reason = queued.splitlines()[0].partition("|")
    else:
        ended = run("spur", "history", "-j", number, "-o", "State", "-n").stdout.split()
        if not ended:
            return {"phase": "Pending", "message": "spur does not show the job yet"}
        status, reason = ended[0].rstrip("+"), ""
    if status in PHASES:
        return {"phase": PHASES[status], "message": reason.strip() if status == "PENDING" else ""}
    if status in OVER:
        return {"phase": OVER[status], "message": ""}
    return {"phase": "Failed", "message": status}


def create(folder, payload):
    def word(name, value):
        if not isinstance(value, str) or not WORD.fullmatch(value):
            raise Refused(f"{name} is not a word spur takes")
        return value

    if not isinstance(payload, dict) or payload.get("name") != folder.name:
        raise Refused("the job's name is not the command's")
    image = payload.get("image")
    if not isinstance(image, str) or not IMAGE.fullmatch(image):
        raise Refused("the image is not pinned by digest")
    account, qos, partition = (word(name, payload.get(name)) for name in ("account", "qos", "partition"))
    resources = payload.get("resources") or {}
    memory, gpus = (
        word("resources.memory", resources.get("memory")),
        word("resources.gpus", resources.get("gpus")),
    )
    cpus, minutes, pending = resources.get("cpus"), payload.get("minutes"), payload.get("pending_minutes")
    if not all(isinstance(value, int) and 0 < value < 100000 for value in (cpus, minutes, pending)):
        raise Refused("resources.cpus, minutes and pending_minutes are numbers")
    environment = payload.get("env")
    if not isinstance(environment, dict) or not all(
        VARIABLE.fullmatch(name) and isinstance(value, str) and "\n" not in value and "\r" not in value
        for name, value in environment.items()
    ):
        raise Refused("env is names and one-line values")
    entry = payload.get("entry")
    if not isinstance(entry, str) or not entry:
        raise Refused("the job has no entry")
    model_secret = word("model_secret", payload.get("model_secret"))
    secret = ROOT / "secrets" / model_secret
    if not all((secret / name).is_file() for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL")):
        raise Refused(
            f"the cluster has no secret {model_secret} with ANTHROPIC_API_KEY and ANTHROPIC_BASE_URL"
        )

    try:
        excluded = (ROOT / "exclude").read_text().strip()
    except OSError:
        excluded = ""
    if excluded and not NODES.fullmatch(excluded):
        raise Refused("the cluster's exclude file is not a list of nodes")

    folder.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        folder.mkdir(mode=0o700)
    except FileExistsError:
        raise Refused(f"the job {folder.name} exists") from None
    try:
        (folder / "env").write_text("".join(f"{name}={value}\n" for name, value in environment.items()))
        (folder / "entry.sh").write_text(entry)
        (folder / "job.sh").write_text(
            JOB.format(name=folder.name, folder=folder, secret=secret, model_secret=model_secret, image=image)
        )
        # The job starts with none of the login shell's environment.
        wrap = f"exec env -i PATH=/usr/local/bin:/usr/bin:/bin HOME={shlex.quote(str(Path.home()))} "
        wrap += f"/usr/bin/bash {shlex.quote(str(folder / 'job.sh'))}"
        # A job nobody waits for any more does not start: spur cancels one still pending then.
        last_start = datetime.now(timezone.utc) + timedelta(minutes=pending)
        submitted = run(
            "spur", "submit", "--parsable", "-A", account, "-q", qos, "-p", partition, "-N", "1",
            "-c", str(cpus), "--mem", memory, f"--gpus-per-node={gpus}", "-t", f"{minutes // 60}:{minutes % 60:02d}:00",
            "--deadline", last_start.strftime("%Y-%m-%dT%H:%M:%SZ"), *(("-x", excluded) if excluded else ()),
            "-J", folder.name, "--export=NONE", "--chdir", str(folder), "--output", str(folder / "job.log"),
            "--wrap", wrap,
        )  # fmt: skip
        number = submitted.stdout.strip()
        if submitted.returncode or not number.isdigit():
            raise RuntimeError(
                f"spur did not take the job: {(submitted.stderr or submitted.stdout).strip()[-400:]}"
            )
        (folder / "job.id").write_text(number + "\n")
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return {"job": number}


def log(folder, lines):
    try:
        with open(folder / "job.log", errors="replace") as file:
            return {"logs": file.read().splitlines()[-lines:]}
    except OSError:  # Until the job starts
        return {"logs": []}


def delete(folder):
    if not folder.is_dir():
        return {}
    try:
        number = (folder / "job.id").read_text().strip()
    except OSError:
        number = None
    for wait in (0, 2, 5, 10, 20, 30):
        time.sleep(wait)
        if not number or (state(folder) or {}).get("phase") not in ("Pending", "Running"):
            break
        run("spur", "cancel", number)
    else:
        raise RuntimeError(f"{folder.name} is still {state(folder)['phase']} after its cancel")
    shutil.rmtree(folder)
    return {}


def main():
    command = sys.argv[1:]
    if not command:
        command = os.environ.get("SSH_ORIGINAL_COMMAND", "").split()
        command = command[len(ASKED) :] if command[: len(ASKED)] == ASKED else command
    try:
        if len(command) < 2 or not NAME.fullmatch(command[1]):
            raise Refused("the gate takes `state|create|log|delete <name>`, a name being shp-...")
        folder = ROOT / "batches" / command[1]
        if command[0] == "state" and len(command) == 2:
            answer = state(folder)
        elif command[0] == "create" and len(command) == 2:
            try:
                payload = json.loads(sys.stdin.read())
            except ValueError:
                raise Refused("the job is not JSON") from None
            answer = create(folder, payload)
        elif command[0] == "log" and len(command) == 3 and command[2].isdigit():
            answer = log(folder, int(command[2]))
        elif command[0] == "delete" and len(command) == 2:
            answer = delete(folder)
        else:
            raise Refused("the gate takes `state|create|log|delete <name>`")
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
