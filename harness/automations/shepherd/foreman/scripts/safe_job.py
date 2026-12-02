"""A shell script as one Primus-SaFE workload, the way AKLR's GPU CI runs its tests (.github/scripts/safe_gpu_job.py).

A step is a shell script. `submit` creates a workload of the policy's kind in its workspace whose pod runs it in
`execution.image`; nothing can be sent to or fetched from the pod afterwards, so what the step needs rides in
the workload (`--input`, a small directory, at `$INPUT`) and what it returns rides the pod's log (the files it
leaves in `$OUTPUT`). Keep both small: the node rotates the log at 10 MiB, so a step writes its bulk to files
and prints little.

`safe_job.py submit --config <file> --name <workload> --script <file> --timeout-minutes <n>
[--env K=V]... [--env-file <KEY=VALUE lines>] [--input <dir>]` prints `{"name": ...}`. The name is the
workload's ID: a second submit of it is refused, so a lost reply is reconciled with `status`.
`safe_job.py status --config <file> --name <workload>` prints its `phase` (`absent` once SaFE has none), and,
from the pod's log, the end of the step's `output` and its `exit_code` once it ended (124: its time limit).
`safe_job.py collect --config <file> --name <workload> --output <new dir>` unpacks an ended step's `$OUTPUT`:
regular files only, the whole archive or nothing.
`safe_job.py delete --config <file> --name <workload>` deletes it and prints `absent` only once SaFE has none.
The API key is the environment variable `SHEPHERD_SAFE_API_KEY` and is never printed. Exit 2: error.
"""

import argparse
import base64
import hashlib
import io
import json
import os
import re
import shutil
import ssl
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import HTTPSHandler, Request, build_opener

# SaFE keeps a workload's ID as given only in this form.
NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
VARIABLE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# The script and the input ride the workload's environment, which the cluster stores whole.
CARRIED_BYTES = 512 * 1024
OUTPUT_LINES = 40


class Pod:
    """The pod's side: run the step, print its output and its `$OUTPUT`, then idle."""

    STARTED = Path("/dev/shm/shepherd-step-started")

    @classmethod
    def run(cls, once):
        try:
            # The workload restarts a container that died: the step would run again from its start.
            if not once:
                if cls.STARTED.exists():
                    raise RuntimeError("the container restarted during the step")
                cls.STARTED.touch()
            work = Path(tempfile.mkdtemp())
            inputs, output = work / "input", work / "output"
            output.mkdir()
            if os.environ.get("SHEPHERD_DIR"):
                # A spur job (spur_job.py): the script and the input are files the job mounts.
                source = Path(os.environ["SHEPHERD_DIR"])
                shutil.copytree(source / "input", inputs)
                shutil.copy(source / "step.sh", work / "step.sh")
            else:
                inputs.mkdir()
                carried = base64.b64decode(os.environ.get("SHEPHERD_INPUT", ""))
                if carried:
                    with tarfile.open(fileobj=io.BytesIO(carried)) as archive:
                        # `submit` packed regular files only, by relative path.
                        for member in archive.getmembers():
                            target = inputs / member.name
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_bytes(archive.extractfile(member).read())
                (work / "step.sh").write_bytes(base64.b64decode(os.environ["SHEPHERD_SCRIPT"]))
            step = subprocess.Popen(
                # timeout leads a process group: what the step left in it would hold the output open.
                '{ timeout -k 60s "${TIMEOUT_MINUTES}m" bash "$STEP" & wait $!; code=$?; '
                "kill -s KILL -- -$! 2> /dev/null; exit $code; }",
                shell=True,
                cwd=work,
                env=dict(os.environ, STEP=str(work / "step.sh"), INPUT=str(inputs), OUTPUT=str(output)),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
            )
            for line in step.stdout:
                print(f"step | {line.rstrip()[:2000]}")
            code = step.wait() & 255
            archive = Path(shutil.make_archive(str(work / "returned"), "gztar", output)).read_bytes()
            chunks = [archive[start : start + 3072] for start in range(0, len(archive), 3072)]
            for chunk in chunks:
                print("SHEPHERD_DATA", base64.b64encode(chunk).decode())
            print("SHEPHERD_DONE", code, len(chunks), hashlib.sha256(archive).hexdigest())
        except Exception as error:
            print(f"SHEPHERD_ERROR {error!r}")
        while not once:
            time.sleep(3600)


class Safe:
    def __init__(self, config):
        execution = config["execution"]
        self.image = execution["image"]
        settings = execution["safe"]
        self.url = settings["url"].rstrip("/") + "/api/v1/workloads"
        self.workspace = settings["workspace"]
        # Deployment is an Infer workload, PyTorchJob a Train one: a workspace limits each scope's runtime apart.
        self.kind = settings["kind"]
        if self.kind not in ("Deployment", "PyTorchJob"):
            raise ValueError("execution.safe.kind is Deployment or PyTorchJob")
        self.resources = dict(settings["resources"])
        self.queue_minutes = int(settings.get("queue_minutes", 60))
        # From the job's environment, never from a file: nothing an agent's sandbox mounts holds it.
        self.key = os.environ.get("SHEPHERD_SAFE_API_KEY", "").strip()
        if not self.key:
            raise ValueError("SHEPHERD_SAFE_API_KEY is not set")
        context = ssl.create_default_context()
        # SaFE's certificate is signed by AMD's own CA.
        for url in settings.get("ca_urls") or ():
            if not url.startswith("https://"):
                raise ValueError("ca_urls are https URLs")
            with build_opener().open(url, timeout=60) as response:
                context.load_verify_locations(cadata=response.read().decode())
        self.http = build_opener(HTTPSHandler(context=context))

    def api(self, method, suffix="", payload=None):
        """The answer, or None when SaFE itself says there is no such workload."""
        request = Request(self.url + suffix, method=method, data=payload and json.dumps(payload).encode())
        request.add_header("Content-Type", "application/json")
        # Unredirected: a redirect never receives the key.
        request.add_unredirected_header("Authorization", "Bearer " + self.key)
        for retry in range(6):
            try:
                with self.http.open(request, timeout=60) as response:
                    return json.loads(response.read() or "{}")
            except HTTPError as error:
                reason = error.read().decode(errors="replace")[:500]
                # A 404 without SaFE's errorCode is a gateway's: the workload may still be there.
                gateway = error.code == 404 and "errorCode" not in reason
                if error.code == 404 and not gateway:
                    return None
                if retry == 5 or not (gateway or error.code in {408, 429} or error.code >= 500):
                    raise RuntimeError(f"SaFE answered {error.code} to {method} {suffix}: {reason}") from None
            except (OSError, HTTPException):
                if retry == 5:
                    raise
            time.sleep(2**retry)

    def submit(self, name, script, minutes, env, inputs):
        if self.api("GET", "/" + name) is not None:
            raise ValueError(f"workload {name} exists: read it with status, never submit it again")
        source = base64.b64encode(Path(__file__).read_bytes()).decode()
        command = f'f=$(mktemp) && echo {source} | base64 -d > "$f" && exec python3 "$f" pod'
        carried = {"SHEPHERD_SCRIPT": base64.b64encode(script).decode()}
        if inputs is not None:
            carried["SHEPHERD_INPUT"] = base64.b64encode(self.packed(inputs)).decode()
        if sum(map(len, carried.values())) > CARRIED_BYTES:
            raise ValueError(f"the script and the input exceed {CARRIED_BYTES} bytes once encoded")
        self.api(
            "POST",
            payload=dict(
                workloadId=name,
                displayName=name,
                workspaceId=self.workspace,
                groupVersionKind={"kind": self.kind, "version": "v1"},
                resources=[dict(self.resources, replica=1)],
                images=[self.image],
                useWorkspaceStorage=False,
                entryPoints=[base64.b64encode(command.encode()).decode()],
                # CI's medium, a pull request's: main's GPU runs, at high, go first.
                priority=1,
                # SaFE counts from the dispatch, the wait for a node included; the pod limits the step.
                timeout=(minutes + self.queue_minutes) * 60,
                # A step leaves the GPUs idle for longer than the workspace lets a workload be.
                lowUtilizationExempt=True,
                env={**env, **carried, "TIMEOUT_MINUTES": str(minutes)},
            ),
        )
        # SaFE answers 404 for the first moments after it accepts a workload.
        for _ in range(30):
            if self.api("GET", "/" + name) is not None:
                return {"name": name}
            time.sleep(2)
        raise RuntimeError(f"SaFE accepted {name} and does not show it")

    @staticmethod
    def packed(directory):
        """The directory's regular files as a tar.gz; anything else in it is refused."""
        directory = Path(directory)
        packed = io.BytesIO()
        with tarfile.open(fileobj=packed, mode="w:gz") as archive:
            for path in sorted(directory.rglob("*")):
                mode = path.lstat().st_mode
                if stat.S_ISDIR(mode):
                    continue
                if not stat.S_ISREG(mode):
                    raise ValueError(f"{path} is not a regular file")
                archive.add(path, arcname=path.relative_to(directory).as_posix(), recursive=False)
        return packed.getvalue()

    def state(self, name):
        """The workload as the scheduler has it: its `phase`, a `message`; None when it has none."""
        return self.api("GET", "/" + name)

    def log(self, name, state, lines=4000):
        pods = state.get("pods") or []
        if not pods:
            return []
        suffix = f"/{name}/pods/{quote(pods[0]['podId'], safe='')}/logs?tailLines={lines}"
        try:
            return (self.api("GET", suffix) or {}).get("logs") or []
        except RuntimeError:  # HTTP 500 until the container has started
            return []

    def status(self, name, lines=4000):
        state = self.state(name)
        if state is None:
            return {"name": name, "phase": "absent"}, []
        status = {"name": name, "phase": state["phase"]}
        if state.get("message"):
            status["message"] = state["message"]
        log = self.log(name, state, lines)
        output = [line[7:] for line in log if line.startswith("step | ")]
        if output:
            status["output"] = output[-OUTPUT_LINES:]
        for line in log:
            if line.startswith("SHEPHERD_DONE "):
                status["exit_code"] = int(line.split()[1])
            elif line.startswith("SHEPHERD_ERROR "):
                status["error"] = line[15:]
        return status, log

    def collect(self, name, output):
        output = Path(output)
        if output.exists():
            raise ValueError(f"{output} exists")
        status, log = self.status(name)
        done = [line.split() for line in log if line.startswith("SHEPHERD_DONE ")]
        if not done:
            raise ValueError(f"{name} has not ended: {status.get('error') or status['phase']}")
        _, code, count, checksum = done[-1]
        # Read again, far enough back for every chunk.
        _, log = self.status(name, int(count) + 4000)
        chunks = [line[14:] for line in log if line.startswith("SHEPHERD_DATA ")][-int(count) :]
        archive = b"".join(base64.b64decode(chunk, validate=True) for chunk in chunks)
        if len(chunks) != int(count) or hashlib.sha256(archive).hexdigest() != checksum:
            raise ValueError("the pod's log did not return the output whole")
        files = []
        with tarfile.open(fileobj=io.BytesIO(archive)) as packed:
            members = packed.getmembers()
            for member in members:
                path = Path(member.name)
                if not (member.isreg() or member.isdir()) or path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"{member.name} is not a regular file under the output")
            staged = Path(tempfile.mkdtemp(dir=output.parent, prefix=output.name + "."))
            try:
                for member in members:
                    target = staged / member.name
                    if member.isdir():
                        target.mkdir(parents=True, exist_ok=True)
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(packed.extractfile(member).read())
                    files.append(Path(member.name).as_posix())
                staged.rename(output)
            except BaseException:
                shutil.rmtree(staged, ignore_errors=True)
                raise
        return {"name": name, "exit_code": int(code), "sha256": checksum, "files": sorted(files)}

    def delete(self, name):
        # SaFE answers a DELETE the same with or without the workload: only a later GET observes it gone.
        for wait in (0, 2, 5, 10, 20):
            time.sleep(wait)
            if self.api("GET", "/" + name) is None:
                return {"name": name, "phase": "absent"}
            self.api("DELETE", "/" + name)
        state = self.api("GET", "/" + name)
        if state is None:
            return {"name": name, "phase": "absent"}
        raise RuntimeError(f"{name} is still {state['phase']} after its delete")


def environment(pairs, file):
    lines = list(pairs)
    if file:
        lines += [
            line for line in Path(file).read_text().splitlines() if line.strip() and not line.startswith("#")
        ]
    env = {}
    for line in lines:
        name, separator, value = line.partition("=")
        if (
            not separator
            or not VARIABLE.fullmatch(name)
            or name.startswith("SHEPHERD_")
            or name == "TIMEOUT_MINUTES"
        ):
            raise ValueError("an environment entry is NAME=value, and not one of the step's own names")
        env[name] = value
    return env


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    pod = commands.add_parser("pod")
    pod.add_argument("--exit", action="store_true", help="return after the step instead of idling (tests)")
    for command in ("submit", "status", "collect", "delete"):
        sub = commands.add_parser(command)
        sub.add_argument("--config", required=True)
        sub.add_argument("--name", required=True)
        if command == "submit":
            sub.add_argument("--script", required=True)
            sub.add_argument("--timeout-minutes", required=True, type=int)
            sub.add_argument("--env", action="append", default=[], metavar="NAME=VALUE")
            sub.add_argument("--env-file", help="NAME=value lines, e.g. the campaign's model access")
            sub.add_argument("--input", help="a directory of regular files, unpacked at $INPUT")
        elif command == "collect":
            sub.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "pod":
        sys.stdout.reconfigure(line_buffering=True)
        Pod.run(args.exit)
        return 0
    try:
        import yaml

        if not NAME.fullmatch(args.name):
            raise ValueError(
                "a workload name is at most 40 of a-z, 0-9 and -, starting with a letter or digit"
            )
        with open(args.config, encoding="utf-8") as stream:
            safe = Safe(yaml.safe_load(stream))
        if args.command == "submit":
            if args.timeout_minutes <= 0:
                raise ValueError("--timeout-minutes is a positive number of minutes")
            result = safe.submit(
                args.name,
                Path(args.script).read_bytes(),
                args.timeout_minutes,
                environment(args.env, args.env_file),
                args.input,
            )
        elif args.command == "status":
            result, _ = safe.status(args.name)
        elif args.command == "collect":
            result = safe.collect(args.name, args.output)
        else:
            result = safe.delete(args.name)
        print(json.dumps(result))
    except Exception as exc:  # Whatever fails, the caller reads one line and treats the operation as unknown.
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
