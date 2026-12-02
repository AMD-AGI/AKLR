"""A shell script as one spur job on a whole node, with safe_job.py's interface (submit, status, collect, delete).

Everything goes through the login node over ssh. `submit` leaves a directory `<root>/<name>` there, on the
filesystem the nodes share: the step, its input, its environment (a file only its owner reads) and the job
script, which runs safe_job.py's pod side in `execution.image` with docker. The job's output is the file
`log` in that directory, in the pod's format, so `status` and `collect` read it as safe_job.py reads a pod's
log. `delete` cancels the job and removes the directory.

The login node is the environment variable `SHEPHERD_SPUR_LOGIN` (`user@host`), its host keys
`SHEPHERD_SPUR_KNOWN_HOSTS` (known_hosts lines) and the user's private key `SHEPHERD_SPUR_SSH_KEY`; none
is ever printed.
"""

import base64
import os
import re
import shlex
import subprocess
import tempfile
from pathlib import Path

from safe_job import NAME, VARIABLE, Safe

PATH = re.compile(r"/[A-Za-z0-9_./$-]+")
WORD = re.compile(r"[A-Za-z0-9_.-]+")
WAITING = {"PENDING", "CONFIGURING"}
RUNNING = {"RUNNING", "COMPLETING", "SUSPENDED"}

SUBMIT = r"""
set -uo pipefail
umask 077
mkdir -p "$root" || exit 1
mkdir "$d" 2> /dev/null || { echo SHEPHERD_EXISTS; exit 0; }
base64 -d <<'SHEPHERD_ARCHIVE' | tar -xzf - -C "$d" || { rm -rf "$d"; exit 1; }
@ARCHIVE@
SHEPHERD_ARCHIVE
cat > "$d/job.sh" <<JOB
#!/bin/bash
# Cancelling the job ends this script, not the container docker runs for it.
trap 'docker rm -f $name > /dev/null 2>&1' EXIT
trap 'exit 143' TERM INT HUP
docker run --rm --init --name $name --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
  --env-file "$d/env" -e SHEPHERD_DIR=/job -v "$d:/job:ro" $image python3 /job/safe_job.py pod --exit &
wait \$!
JOB
out=$(cd "$d" && spur submit --parsable -J "$name" -N 1 --gpus-per-node "$gpus" --exclusive -t "$time" \
  -p "$partition" -A "$account" -q "$qos" -o "$d/log" -e "$d/log" "$d/job.sh" 2>&1)
job=$(grep -Eo '^[0-9]+' <<< "$out" | tail -1)
if [[ -z $job ]]; then
  rm -rf "$d"
  echo "SHEPHERD_REFUSED $(tr '\n' ' ' <<< "$out")"
  exit 0
fi
echo "$job" > "$d/jobid"
echo "SHEPHERD_JOB $job"
"""

STATE = r"""
[[ -f $d/jobid ]] || { echo SHEPHERD_ABSENT; exit 0; }
job=$(< "$d/jobid")
state=$(squeue -j "$job" -h -o '%T|%r' 2> /dev/null | head -1)
# A job the queue no longer shows has ended only when the history says how.
[[ -n $state ]] || state="$(spur history -j "$job" -o State -n 2> /dev/null | head -1 | tr -d ' ')|"
echo "SHEPHERD_STATE $state"
"""

LOG = r"""
tail -n "$lines" "$d/log" 2> /dev/null || true
"""

DELETE = r"""
if [[ -f $d/jobid ]]; then
  job=$(< "$d/jobid")
  spur cancel "$job" > /dev/null 2>&1 || true
  for _ in $(seq 30); do
    [[ -z $(squeue -j "$job" -h -o '%T' 2> /dev/null) ]] && break
    sleep 2
  done
  [[ -z $(squeue -j "$job" -h -o '%T' 2> /dev/null) ]] || { echo SHEPHERD_STILL; exit 0; }
fi
rm -rf "$d"
echo SHEPHERD_ABSENT
"""


class Spur(Safe):
    def __init__(self, config):
        execution = config["execution"]
        self.image = execution["image"]
        settings = execution["spur"]
        self.settings = {
            key: str(settings[key]) for key in ("root", "partition", "account", "qos", "gpus_per_node")
        }
        if not PATH.fullmatch(self.settings["root"]):
            raise ValueError(
                "execution.spur.root is an absolute path of plain characters; $USER is the login's"
            )
        for key in ("partition", "account", "qos", "gpus_per_node"):
            if not WORD.fullmatch(self.settings[key]):
                raise ValueError(f"execution.spur.{key} is one plain word")
        if not re.fullmatch(r"[A-Za-z0-9_./:@-]+", self.image):
            raise ValueError("execution.image is an image reference")
        self.queue_minutes = int(settings.get("queue_minutes", 60))
        # From the job's environment, never from a file an agent's sandbox mounts.
        secrets = {}
        for name in ("SHEPHERD_SPUR_LOGIN", "SHEPHERD_SPUR_KNOWN_HOSTS", "SHEPHERD_SPUR_SSH_KEY"):
            secrets[name] = os.environ.get(name, "").strip()
            if not secrets[name]:
                raise ValueError(f"{name} is not set")
        self.login = secrets["SHEPHERD_SPUR_LOGIN"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+@[A-Za-z0-9.-]+", self.login):
            raise ValueError("SHEPHERD_SPUR_LOGIN is user@host")
        self.keys = tempfile.TemporaryDirectory()
        for file, name in (("key", "SHEPHERD_SPUR_SSH_KEY"), ("known_hosts", "SHEPHERD_SPUR_KNOWN_HOSTS")):
            path = Path(self.keys.name) / file
            path.touch(mode=0o600)
            path.write_text(secrets[name] + "\n")

    def remote(self, script, name, **variables):
        """The script's output on the login node, run by bash whatever the login shell is."""
        variables = {"root": self.settings["root"], "name": name, **variables}
        head = "".join(
            # The root may name $USER, which the login node expands; the rest is quoted whole.
            f'{key}="{value}"\n' if key == "root" else f"{key}={shlex.quote(str(value))}\n"
            for key, value in variables.items()
        )
        result = subprocess.run(
            [
                "ssh",
                *("-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=yes"),
                *("-o", f"UserKnownHostsFile={self.keys.name}/known_hosts", "-o", "ConnectTimeout=30"),
                *("-i", f"{self.keys.name}/key", self.login, "exec bash -s"),
            ],
            input=head + 'd="$root/$name"\n' + script,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=300,
        )
        if result.returncode:
            raise RuntimeError(
                f"the login node answered {result.returncode}: {(result.stderr or result.stdout).strip()[-300:]}"
            )
        return result.stdout.splitlines()

    def submit(self, name, script, minutes, env, inputs):
        if not NAME.fullmatch(name):
            raise ValueError("a job name is at most 40 of a-z, 0-9 and -")
        lines = []
        for key, value in {**env, "TIMEOUT_MINUTES": str(minutes)}.items():
            if not VARIABLE.fullmatch(key) or "\n" in str(value):
                raise ValueError(f"{key} is not a name with a one-line value")
            lines.append(f"{key}={value}\n")
        with tempfile.TemporaryDirectory() as staged:
            staged = Path(staged)
            (staged / "input").mkdir()
            if inputs is not None:
                # packed() refuses what is not a regular file.
                self.packed(inputs)
                subprocess.run(["cp", "-r", f"{inputs}/.", str(staged / "input")], check=True)
            (staged / "step.sh").write_bytes(script)
            (staged / "safe_job.py").write_bytes((Path(__file__).parent / "safe_job.py").read_bytes())
            (staged / "env").write_text("".join(lines))
            archive = base64.encodebytes(self.packed(staged)).decode()
        try:
            out = self.remote(
                SUBMIT.replace("@ARCHIVE@", archive.strip()),
                name,
                image=self.image,
                # The pod stops the step at its limit; the job's own is past it, for the output to be printed.
                time=f"{(minutes + 15) // 60}:{(minutes + 15) % 60:02d}:00",
                gpus=self.settings["gpus_per_node"],
                **{key: self.settings[key] for key in ("partition", "account", "qos")},
            )
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            # The job may have been taken all the same: nothing of it stays.
            try:
                self.delete(name)
            except Exception:
                pass
            raise RuntimeError(f"the login node did not take {name}: {error}") from None
        if "SHEPHERD_EXISTS" in out:
            raise ValueError(f"job {name} exists: read it with status, never submit it again")
        if not any(line.startswith("SHEPHERD_JOB ") for line in out):
            refused = [line[17:] for line in out if line.startswith("SHEPHERD_REFUSED ")]
            raise RuntimeError(f"spur did not take {name}: {(refused or ['no job number'])[0][:400]}")
        return {"name": name}

    def state(self, name):
        self.ended = None
        out = self.remote(STATE, name)
        if "SHEPHERD_ABSENT" in out:
            return None
        found = [line[15:] for line in out if line.startswith("SHEPHERD_STATE ")]
        if not found:
            raise RuntimeError(f"the login node did not say what became of {name}")
        state, _, reason = found[0].partition("|")
        state = state.split()[0].upper() if state.strip() else ""
        if not state:
            return {"phase": "Unknown"}
        phase = "Pending" if state in WAITING else "Running" if state in RUNNING else state.title()
        if state not in WAITING | RUNNING:
            self.ended = state
        answer = {"phase": phase}
        if reason.strip() and reason.strip() != "None":
            answer["message"] = reason.strip()
        return answer

    def log(self, name, state, lines=4000):
        return self.remote(LOG, name, lines=int(lines))

    def status(self, name, lines=4000):
        status, log = super().status(name, lines)
        if self.ended and "exit_code" not in status and "error" not in status:
            status["error"] = f"the job ended {self.ended} without a result"
        return status, log

    def delete(self, name):
        if "SHEPHERD_ABSENT" not in self.remote(DELETE, name):
            raise RuntimeError(f"job {name} is still queued or running after its cancel")
        return {"name": name, "phase": "absent"}
