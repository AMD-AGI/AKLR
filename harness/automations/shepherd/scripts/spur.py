"""A request's node and its batches on a spur cluster, reached over SSH at its login node.

Only `shepherd.py node` uses it, in the one job that holds the SSH key: no agent reaches the cluster. Every
call here is one of the commands of `spur_gate.py`, the program a person installed on the login node (see that
file, which says what each command does and what a batch's phases are), asked for by its path: where the login
node honors the key's forced command the key is good for nothing else there. A batch's name is
`shp-<issue>-b<n>-<run>-<attempt>` and its request's `shp-r<issue>`: `create` refuses a name the gate has, so
a batch is never queued twice. `state` is None once the gate has none. The key is never an argument and never
part of an error.
"""

import json
import os
import re
import subprocess
import tempfile
import time

NAME, WORD = re.compile(r"shp-[0-9a-z-]{1,80}"), re.compile(r"[0-9a-z-]+")
# The gate, from the home of the cluster's user (spur_gate.py's ASKED).
GATE = ("python3", ".shepherd/spur_gate.py")


class Unreached(RuntimeError):
    """ssh did not reach the login node: nothing was asked of the gate, and what runs on the cluster runs on."""


class Spur:
    def __init__(self, host=None, key=None, known_hosts=None):
        # From the job's environment, never from a file of the runner's: nothing an agent's sandbox mounts holds them.
        self.host = (os.environ.get("SHEPHERD_SPUR_HOST", "") if host is None else host).strip()
        self.key = os.environ.get("SHEPHERD_SPUR_SSH_KEY", "") if key is None else key
        self.known_hosts = (
            os.environ.get("SHEPHERD_SPUR_KNOWN_HOSTS", "") if known_hosts is None else known_hosts
        )
        for name, value in (
            ("SHEPHERD_SPUR_HOST", self.host),
            ("SHEPHERD_SPUR_SSH_KEY", self.key.strip()),
            ("SHEPHERD_SPUR_KNOWN_HOSTS", self.known_hosts.strip()),
        ):
            if not value:
                raise ValueError(f"{name} is not set")
        if self.host.startswith("-") or any(character.isspace() for character in self.host):
            raise ValueError("SHEPHERD_SPUR_HOST is <user>@<host>")

    def gate(self, *command, payload=None):
        """The gate's answer to one of its commands. It refuses with ValueError; anything else is a RuntimeError."""
        # A login node may hand what is asked to a shell: a job's name is never more than the gate's own kind.
        if not NAME.fullmatch(command[1]) or not all(WORD.fullmatch(word) for word in command):
            raise ValueError(f"spur's gate takes no name such as {command[1]!r}")
        asked = " ".join(command)
        for retry in range(4):
            # ssh reads a key only from a file: one of this call's, in memory, that nobody else reads.
            with tempfile.TemporaryDirectory(dir="/dev/shm" if os.path.isdir("/dev/shm") else None) as folder:
                key, hosts = os.path.join(folder, "key"), os.path.join(folder, "known_hosts")
                with open(os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
                    file.write(self.key.strip() + "\n")
                with open(hosts, "w") as file:
                    file.write(self.known_hosts.strip() + "\n")
                options = ["BatchMode=yes", "IdentitiesOnly=yes", "StrictHostKeyChecking=yes"]
                options += [f"UserKnownHostsFile={hosts}", "ConnectTimeout=20", "ServerAliveInterval=15"]
                done = subprocess.run(
                    [
                        "ssh",
                        "-i",
                        key,
                        "-F",
                        "/dev/null",
                        *(part for option in options for part in ("-o", option)),
                    ]
                    + [self.host, "--", *GATE, *command],
                    input=json.dumps(payload) if payload is not None else "",
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
            if done.returncode == 0:
                return json.loads(done.stdout or "null")
            reason = done.stderr.strip()[-500:]
            if done.returncode == 2:
                raise ValueError(f"spur's gate refused `{asked}`: {reason}")
            # 255 is ssh's own: the login node was not reached, and the command may be asked again.
            if done.returncode != 255:
                raise RuntimeError(f"`{asked}` ended with {done.returncode} at spur's gate: {reason}")
            if retry == 3:
                raise Unreached(f"`{asked}` ended with 255 at spur's gate: {reason}")
            time.sleep(2**retry)

    def state(self, name):
        return self.gate("state", name)

    def create(self, payload):
        self.gate("create", payload["name"], payload=payload)

    def node(self, request, payload):
        """`{"job", "new"}`: the request's node, submitted now unless spur still has its last one."""
        return self.gate("node", request, payload=payload)

    def release(self, request):
        self.gate("release", request)

    def drop(self, request):
        self.gate("drop", request)

    def log(self, name, state, lines):
        return (self.gate("log", name, str(int(lines))) or {}).get("logs") or []

    def delete(self, name):
        self.gate("delete", name)
