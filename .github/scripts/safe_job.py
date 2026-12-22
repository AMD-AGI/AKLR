# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import base64
import hashlib
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from contextlib import contextmanager
from functools import wraps
from http.client import HTTPException
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import HTTPSHandler, Request, build_opener

# /dev/shm is the pod's, not the container's: what the tests leave here outlives a restarted container.
DIAGNOSTICS = Path("/dev/shm/aklr-diagnostics")
# A validation pod's checkout, reports archive and precompile: the same paths in the CPU and the GPU job, which
# compiled entries record.
VALIDATION_WORK = Path("/tmp/aklr-validation")
CACHE_FILES = ("manifest.json", "aot-cache.tar")
GATEWAY = "global.primus-safe.amd.com"
GATEWAY_PORT = "2222"


def gib(value):
    return f"{int(value) / 2**30:.1f}" if value and value.isdigit() else value or "?"


def memory_usage():
    """One line: the container's memory against its limit, how long its tasks have stalled on memory and on the
    CPU limit, the node's available memory, the largest processes."""
    cgroup = Path("/sys/fs/cgroup")

    def read(name):
        try:
            return (cgroup / name).read_text().strip()
        except OSError:
            return ""

    def table(name):
        return dict(line.split()[:2] for line in read(name).splitlines() if len(line.split()) >= 2)

    def seconds(microseconds):
        return f"{int(microseconds) / 1e6:.1f}" if microseconds and microseconds.isdigit() else "?"

    if (cgroup / "memory.current").exists():
        stat, events, cpu = table("memory.stat"), table("memory.events"), table("cpu.stat")
        # memory.pressure: "some ..." and "full avg10=... total=<microseconds>", since the container started
        stalled = {
            kind: dict(field.split("=", 1) for field in fields if "=" in field).get("total")
            for kind, *fields in map(str.split, read("memory.pressure").splitlines())
        }
        line = (
            f"cgroup {gib(read('memory.current'))}/{gib(read('memory.max'))} GiB (high {gib(read('memory.high'))}),"
            f" anon {gib(stat.get('anon'))}"
            f" file {gib(stat.get('file'))} shmem {gib(stat.get('shmem'))}, oom_kill {events.get('oom_kill', '?')},"
            f" at max {events.get('max', '?')} times;"
            f" stalled on memory {seconds(stalled.get('some'))} s (every task {seconds(stalled.get('full'))} s),"
            f" on the CPU limit {seconds(cpu.get('throttled_usec'))} s"
        )
    else:
        cgroup = cgroup / "memory"
        stat = table("memory.stat")
        line = (
            f"cgroup {gib(read('memory.usage_in_bytes'))}/{gib(read('memory.limit_in_bytes'))} GiB,"
            f" rss {gib(stat.get('rss'))} cache {gib(stat.get('cache'))} shmem {gib(stat.get('shmem'))},"
            f" failcnt {read('memory.failcnt') or '?'}"
        )
    meminfo = dict(row.split(":", 1) for row in Path("/proc/meminfo").read_text().splitlines())
    available = int(meminfo["MemAvailable"].split()[0]) * 1024
    processes = []
    for status in Path("/proc").glob("[0-9]*/status"):
        try:
            fields = dict(row.split(":", 1) for row in status.read_text().splitlines() if ":" in row)
        except OSError:
            continue
        if "VmRSS" in fields:
            processes.append(
                (int(fields["VmRSS"].split()[0]) * 1024, fields["Name"].strip(), status.parent.name)
            )
    largest = ", ".join(f"{name}[{pid}] {gib(str(rss))}" for rss, name, pid in sorted(processes)[::-1][:5])
    return f"{line}; node available {gib(str(available))} GiB; RSS GiB: {largest}"


def record_memory(log):
    while True:
        try:
            usage = memory_usage()
        except Exception as error:
            usage = f"no sample: {error!r}"
        with log.open("a") as output:
            output.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {usage}\n")
        time.sleep(15)


def print_diagnostics():
    """Print, for the runner, the ends of what the restarted container's tests left in /dev/shm."""
    print("AKLR_DIAG container restarted at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    logs = [DIAGNOSTICS / "memory.log", DIAGNOSTICS / "test.log"]
    # The logs the tests wrote last, e.g. the server's, which the test output leaves out.
    written = [path for path in (DIAGNOSTICS / "reports").rglob("*.log") if path.is_file()]
    logs += sorted(written, key=lambda path: path.stat().st_mtime)[-3:]
    for log, count in zip(logs, (40, 40, 80, 80, 80)):
        if not log.is_file():
            continue
        lines = log.read_text(errors="replace").splitlines()[-count:]
        print(f"AKLR_DIAG ==== {log.relative_to(DIAGNOSTICS)}, its last {len(lines)} lines")
        for line in lines:
            print("AKLR_DIAG", line[:2000])


class NoGpu(RuntimeError):
    """No node took the pod in the minutes the job waits for one (SAFE_PENDING_MINUTES)."""


def report_no_gpu(error, reports):
    """Leave why no GPU ran the job where the job's later steps look, and fail the step."""
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "NOT_RUN").write_text(f"{error}\n")
    print(f"::warning::NOT_RUN, {error}")
    return 1


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def check_cache(directory):
    """The sha256sum lines of the precompile in directory, once it is this job's: regular files bound to its
    commit, image, stack and base, the archive as manifest.json lists it."""
    manifest, archive = (directory / name for name in CACHE_FILES)
    for path in (manifest, archive):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"{path} is not a regular file")
    content = json.loads(manifest.read_bytes())
    for key, variable in (("commit", "GITHUB_SHA"), ("image", "IMAGE"), ("label", "STACK"), ("base", "BASE")):
        if content["binding"].get(key) != os.environ.get(variable, ""):
            raise ValueError(f"the precompile's {key} is not this job's {variable}")
    listed, digest = content["archive"], sha256(archive)
    if (listed["name"], listed["bytes"], listed["sha256"]) != (archive.name, archive.stat().st_size, digest):
        raise ValueError(f"{archive} does not have the name, size and sha256 that {manifest.name} lists")
    return f"{sha256(manifest)}  {manifest.name}\n{digest}  {archive.name}\n".encode()


def report_member(member, destination):
    """tarfile's data filter, for plain files and directories inside the reports only."""
    name = PurePosixPath(member.name)
    if not (member.isreg() or member.isdir()) or name.is_absolute() or ".." in name.parts:
        raise ValueError(f"the reports hold {member.name!r}, not a file or directory inside them")
    return tarfile.data_filter(member, destination)


def retry_connection(operation):
    @wraps(operation)
    def run(*args, **kwargs):
        for attempt in range(20):
            try:
                return operation(*args, **kwargs)
            except (ConnectionError, subprocess.TimeoutExpired):
                if attempt == 19:
                    raise
                time.sleep(30)

    return run


class Pod:
    """OpenSSH commands for a single SaFE pod. Only the gateway and the job's key are trusted."""

    def __init__(self, user, directory):
        self.directory = directory
        options = (
            "IdentitiesOnly=yes",
            "IdentityAgent=none",
            "BatchMode=yes",
            "StrictHostKeyChecking=yes",
            "UserKnownHostsFile=known_hosts",
            "GlobalKnownHostsFile=/dev/null",
            "ConnectTimeout=30",
            "ServerAliveInterval=60",
            "ServerAliveCountMax=3",
        )
        self.argv = [
            "ssh",
            "-T",
            "-F",
            "/dev/null",
            "-i",
            "id_ed25519",
            *(part for option in options for part in ("-o", option)),
            "-p",
            GATEWAY_PORT,
            f"{user}@{GATEWAY}",
        ]

    def run(self, command, **streams):
        result = subprocess.run(
            [*self.argv, command],
            cwd=self.directory,
            env={"PATH": os.environ["PATH"], "LC_ALL": "C"},
            stdout=streams.pop("stdout", subprocess.PIPE),
            stderr=subprocess.PIPE,
            timeout=600,
            **streams,
        )
        if result.returncode:
            reason = result.stderr.decode(errors="replace").strip()[-300:]
            if result.returncode == 255 and not any(
                message in reason
                for message in (
                    "Host key verification failed",
                    "Permission denied",
                    "HOST IDENTIFICATION HAS CHANGED",
                )
            ):
                raise ConnectionError(reason)
            raise RuntimeError(f"pod command {command!r} exited {result.returncode}: {reason}")
        return result.stdout

    @retry_connection
    def command(self, command, data=b""):
        self.run(command, input=data)

    @retry_connection
    def copy(self, local, remote, *, upload):
        """On a disconnect, resume at the destination's byte count. The caller checks the digest."""
        if upload:
            offset = int(self.run(f"touch {remote} && stat -c %s {remote}", input=b""))
            with local.open("rb") as stream:
                stream.seek(offset)
                self.run(f"cat >> {remote}", stdin=stream, stdout=subprocess.DEVNULL)
        else:
            with local.open("ab") as stream:
                self.run(f"tail -c +{stream.tell() + 1} {remote}", stdin=subprocess.DEVNULL, stdout=stream)


def report_failure(error, reports):
    """Leave why the job failed outside its tests (the pod replaced, the reports cut short) where its later steps
    look; the traceback still follows."""
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "FAILED").write_text(f"{error}\n")


class Deployment:
    # Here, not repository variables: a fork's pull request reads none.
    URL = f"https://{GATEWAY}/api/v1"
    # SaFE's certificate is signed by AMD's own CA.
    CA_URLS = (
        "https://raw.githubusercontent.com/AMD-AGI/Primus-SaFE/main/Scripts/setup-certs/amd-root-ca.crt",
        "https://raw.githubusercontent.com/AMD-AGI/Primus-SaFE/main/Scripts/setup-certs/amd-issuing-ca.crt",
    )
    WORKSPACE = "crusoe-hyperloom-cicd"
    CPU_WORKSPACE = "global-cpu"
    pending = None  # the minutes a job in SAFE_WORKSPACE waits for a node there
    RESOURCES = dict(
        replica=1, gpu="8", cpu="96", memory="512Gi", sharedMemory="64Gi", ephemeralStorage="300Gi"
    )
    CPU_RESOURCES = dict(
        replica=1, gpu="0", cpu="48", memory="256Gi", sharedMemory="64Gi", ephemeralStorage="240Gi"
    )

    def __init__(self):
        env = os.environ
        # SAFE_JOB_NAME tells a matrix job's legs apart: they share GITHUB_JOB.
        job = env.get("SAFE_JOB_NAME") or env["GITHUB_JOB"]
        self.name = f"aklr-{env['GITHUB_RUN_ID']}-{env['GITHUB_RUN_ATTEMPT']}-{job}"
        # cpu or gpu in a validation job (validate()); unset in a test script's job, which takes GPUs.
        self.device = env.get("JOB_DEVICE")
        if self.device:
            self.name += f"-{self.device}"
        self.workload = "/workloads/" + quote(self.name, safe="")
        self.marker = f"aklr-ci:{self.name}"
        self.root = None
        self.unsent = None
        fetch = ["curl", "-fsSL", "--retry", "3", "--proto", "=https", "--proto-redir", "=https"]
        certs = subprocess.check_output([*fetch, *self.CA_URLS], text=True)
        self.http = build_opener(HTTPSHandler(context=ssl.create_default_context(cadata=certs)))

    def api(self, method, suffix, payload=None, allow=()):
        request = Request(self.URL + suffix, method=method, data=payload and json.dumps(payload).encode())
        request.add_header("Content-Type", "application/json")
        # Unredirected: a redirect never receives the key.
        request.add_unredirected_header("Authorization", "Bearer " + os.environ["USER_APIKEY"])
        for retry in range(6):
            try:
                with self.http.open(request, timeout=60) as response:
                    return json.loads(response.read() or "{}")
            except HTTPError as error:
                reason = error.read().decode(errors="replace")[:500]
                # A 404 without SaFE's errorCode is a gateway's: the workload may still be there.
                gateway = error.code == 404 and "errorCode" not in reason
                transient = gateway or error.code in {408, 429} or error.code >= 500
                # 409 on a retry: the first try had arrived.
                if not transient and (error.code in allow or (error.code == 409 and retry)):
                    return None
                if retry == 5 or not transient:
                    error.msg = f"{error.msg} from {method} {suffix or self.name}: {reason}"
                    raise
            except (OSError, HTTPException):  # HTTPException: the connection dropped during the answer
                if retry == 5:
                    raise
            time.sleep(2**retry)

    def create(self, script):
        """Start the pod with only the environment requested by the job."""
        env = os.environ
        source = base64.b64encode(Path(__file__).read_bytes()).decode()
        names, mode = env.get("PASS_ENV", "").split(), "pod"
        if self.root:
            mode = "pod validation"
        command = f'f=$(mktemp) && echo {source} | base64 -d > "$f" && exec python3 "$f" {mode}'
        passed = {name: env[name] for name in names if name in env}
        storage = env.get("SAFE_WORKSPACE_STORAGE", "off")
        if storage not in {"off", "readonly"}:
            raise ValueError(f"SAFE_WORKSPACE_STORAGE must be off or readonly, not {storage!r}")
        # Node directories to mount at the same path, e.g. /mnt/hf_cache, the e2e weights.
        hostpaths = env.get("SAFE_HOSTPATH", "").split()
        if any(not path.startswith("/") for path in hostpaths):
            raise ValueError(f"SAFE_HOSTPATH must list absolute paths, not {env['SAFE_HOSTPATH']!r}")
        limit = env.get("SAFE_TIMEOUT_MINUTES", "480")
        if not limit.isdigit() or int(limit) <= 0:
            raise ValueError(f"SAFE_TIMEOUT_MINUTES must be a positive number of minutes, not {limit!r}")
        # The weights and host-side tables of a large model outgrow the default, e.g. e2e perf's.
        resources = self.CPU_RESOURCES if self.root and self.device == "cpu" else self.RESOURCES
        memory = env.get("SAFE_MEMORY", resources["memory"])
        if not re.fullmatch(r"[1-9][0-9]*(Gi|Ti)", memory):
            raise ValueError(f"SAFE_MEMORY must be a whole number of Gi or Ti, not {memory!r}")
        # SAFE_WORKSPACE, a workspace people develop in: the job asks as they do, at the default priority and with no
        # exemption from the low-use stop, and waits in its queue for at most SAFE_PENDING_MINUTES.
        workspace = env.get("SAFE_WORKSPACE", self.WORKSPACE)
        own = workspace == self.WORKSPACE
        if not own:
            if not env.get("SAFE_PENDING_MINUTES", "").isdigit():
                raise ValueError(
                    "A job in SAFE_WORKSPACE names SAFE_PENDING_MINUTES, the minutes it waits for a node"
                )
            self.pending = int(env["SAFE_PENDING_MINUTES"])
        payload = dict(
            workloadId=self.name,
            displayName=self.name,
            workspaceId=workspace,
            groupVersionKind={"kind": "Deployment", "version": "v1"},
            resources=[dict(resources, memory=memory)],
            images=[env["IMAGE"]],
            useWorkspaceStorage=storage != "off",
            workspaceStorageReadOnly=storage == "readonly",
            hostpath=hostpaths,
            entryPoints=[base64.b64encode(command.encode()).decode()],
            priority={"medium": 1, "high": 2}[env["AKLR_GPU_PRIORITY"]] if own else 0,
            # SaFE counts from the workload's start, the wait in the queue not included (Primus-SaFE's
            # SaFE/docs/apis/workload.md), and the pod limits the tests itself: this only stops a Deployment no job
            # deleted.
            timeout=int(limit) * 60,
            env=dict(
                passed,
                TIMEOUT_MINUTES=env["TIMEOUT_MINUTES"],
                AKLR_REPO=f"{env['GITHUB_SERVER_URL']}/{env['GITHUB_REPOSITORY']}",
                AKLR_COMMIT=env["GITHUB_SHA"],
                AKLR_SCRIPT=base64.b64encode(script.encode()).decode(),
            ),
        )
        if resources["gpu"] != "0":
            # The pod has RESOURCES' 96 CPUs, SGLang binds each GPU to its share of the node's.
            payload["env"]["SGLANG_SET_CPU_AFFINITY"] = "0"
        if own:
            # The unit tests leave the GPUs idle for longer than the workspace lets a workload be.
            payload["lowUtilizationExempt"] = True
        else:
            # SaFE removes it from the queue five minutes after the job gives up, should no job delete it.
            payload["pendingTimeout"] = (self.pending + 5) * 60
        self.api("POST", "/workloads", payload=payload)
        # SaFE answers 404 for the first moments after it accepts a workload.
        for _ in range(30):
            if self.api("GET", self.workload, allow=(404,)):
                break
            time.sleep(2)
        priority = env["AKLR_GPU_PRIORITY"] if own else "default"
        print(f"🚀 Workload {self.name} in {workspace}, {env['IMAGE']} at {priority} priority")

    def delete(self):
        # Twice: SaFE does not see a workload for the first moments after it accepts one, and
        # answers a DELETE the same with or without it.
        for wait in (5, 0):
            self.api("DELETE", self.workload)
            time.sleep(wait)
        print(f"🧹 Deleted the workload {self.name}")

    def validate(self, script):
        """Stage CPU outputs in RUNNER_TEMP and check them before requesting a GPU pod."""
        env = os.environ
        workspace = {"cpu": self.CPU_WORKSPACE, "gpu": self.WORKSPACE}.get(self.device)
        if not workspace or env.get("SAFE_WORKSPACE", self.WORKSPACE) != workspace:
            raise ValueError(
                f"JOB_DEVICE={self.device} in SAFE_WORKSPACE={env.get('SAFE_WORKSPACE')}: a validation job runs"
                f" on cpu in {self.CPU_WORKSPACE} or on gpu in {self.WORKSPACE}"
            )
        self.known_hosts = env.get("SAFE_KNOWN_HOSTS") or env.get("SAFE_GATEWAY_KEYS")
        gateway = f"[{GATEWAY}]:{GATEWAY_PORT}"
        if self.known_hosts and not any(
            len(fields) >= 3 and gateway in fields[0].split(",")
            for fields in map(str.split, self.known_hosts.splitlines())
        ):
            raise ValueError(f"SAFE_KNOWN_HOSTS must pin {gateway}")
        if not self.known_hosts:
            # Also accept hosts already pinned by the runner's OpenSSH configuration.
            for path in (Path("/etc/ssh/ssh_known_hosts"), Path.home() / ".ssh/known_hosts"):
                if path.is_file():
                    pinned = subprocess.run(
                        ["ssh-keygen", "-F", gateway, "-f", path], capture_output=True, text=True
                    )
                    if pinned.returncode == 0:
                        self.known_hosts = pinned.stdout
                        break
        if not self.known_hosts:
            raise ValueError(f"pin {gateway} via OpenSSH or SAFE_KNOWN_HOSTS on this runner")
        root = Path(env["RUNNER_TEMP"]).absolute()
        reports = root / f"{self.device}-reports"
        cache = root / "precompile"
        for path in (*reversed(root.parents), root, cache, reports, root / "cpu-reports"):
            if path.is_symlink():
                raise ValueError(f"{path} is a symbolic link")
        if reports.exists() or self.device == "cpu" and cache.exists():
            raise ValueError(f"{root} holds the files of an earlier run")
        self.root = root
        setup = f"export PRECOMPILE_DIR={VALIDATION_WORK}/precompile\n"
        if self.device == "gpu":
            self.unsent = check_cache(cache)
            self.uploads = [cache / name for name in CACHE_FILES]
            if env.get("AKLR_BASELINE_AITER"):
                baseline = root / "cpu-reports/baseline.tar.gz"
                if baseline.is_symlink() or not baseline.is_file():
                    raise ValueError("missing CPU baseline archive")
                self.uploads.append(baseline)
                self.unsent += f"{sha256(baseline)}  {baseline.name}\n".encode()
            setup += 'until test -d "$PRECOMPILE_DIR"; do sleep 5; done\n'
        self.create(setup + script)
        return self.collect(reports)

    def revoke(self):
        """Remove this attempt's temporary keys, including any left by cancellation."""
        offset = 0
        owned = []
        while True:
            page = self.api("GET", f"/publickeys?limit=100&offset={offset}")
            keys = page["items"]
            for key in keys:
                fields = (key.get("publicKey") or "").split()
                if (
                    key.get("description") == self.marker
                    and len(fields) == 3
                    and fields[0] == "ssh-ed25519"
                    and fields[2] == self.marker
                ):
                    owned.append(int(key["id"]))
            offset += len(keys)
            if offset >= page["totalCount"]:
                break
            if not keys:
                raise RuntimeError("SaFE returned an incomplete list of public keys")
        for key_id in owned:
            self.api("DELETE", f"/publickeys/{key_id}", allow=(404,))

    def ssh_user(self, pod):
        workspace = os.environ.get("SAFE_WORKSPACE", self.WORKSPACE)
        owner = self.api("GET", "/users/self")["id"]
        state = self.api("GET", self.workload)
        expected = {
            "workloadId": self.name,
            "displayName": self.name,
            "userId": owner,
            "workspaceId": workspace,
            "phase": "Running",
        }
        if (
            not owner
            or any(state.get(k) != v for k, v in expected.items())
            or state["groupVersionKind"]["kind"] != "Deployment"
        ):
            raise ValueError(f"unexpected deployment for {self.name}")
        (current,) = state["pods"]
        if current["phase"] != "Running" or current["podId"] != pod:
            raise ValueError(f"pod {pod} is no longer running")
        match = re.fullmatch(
            r"ssh -o ServerAliveInterval=[0-9]+ "
            r"([A-Za-z0-9][A-Za-z0-9_-]*\.(?P<pod>[A-Za-z0-9_-]+)\.[A-Za-z0-9_.-]+\.bash\.(?P<workspace>[A-Za-z0-9_-]+))"
            + re.escape(f"@{GATEWAY} -p {GATEWAY_PORT}"),
            current["sshCommand"],
        )
        if not match or match["pod"] != pod or match["workspace"] != workspace:
            raise ValueError(f"unexpected SSH destination for {pod} in {workspace}")
        return match[1]

    @contextmanager
    def session(self, pod):
        user = self.ssh_user(pod)
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            Path(directory, "known_hosts").write_text(self.known_hosts)
            subprocess.run(
                ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", self.marker, "-f", "id_ed25519"],
                cwd=directory,
                check=True,
                timeout=60,
            )
            public = Path(directory, "id_ed25519.pub").read_text().strip()
            try:
                self.api(
                    "POST", "/publickeys", dict(name=self.marker, description=self.marker, publicKey=public)
                )
                yield Pod(user, directory)
            finally:
                self.revoke()

    def send(self, pod):
        """Publish the precompile at the pod's PRECOMPILE_DIR, whole and checked, once."""
        published = VALIDATION_WORK / "precompile"
        incoming = f"{published}.incoming"
        with self.session(pod) as session:
            session.command(f"mkdir -p {incoming}")
            for path in self.uploads:
                session.copy(path, f"{incoming}/{path.name}", upload=True)
            session.command(
                f"if test -d {published}; then cd {published} && sha256sum --check --status; "
                f"else cd {incoming} && sha256sum --check --status && mv -T {incoming} {published}; fi",
                self.unsent,
            )
        self.unsent = None

    def receive(self, pod, reports, checksum, code):
        """Publish the pod's reports at reports and, after a passed CPU validation, its precompile."""
        with self.session(pod) as session, tempfile.TemporaryDirectory(dir=self.root) as staging:
            archive, unpacked = Path(staging, "reports.tar.gz"), Path(staging, "reports")
            session.copy(archive, f"{VALIDATION_WORK}/reports.tar.gz", upload=False)
            if sha256(archive) != checksum:
                raise ValueError("The reports archive is not the one the pod logged")
            unpacked.mkdir()
            with tarfile.open(archive) as tar:
                tar.extractall(unpacked, filter=report_member)
            unpacked.rename(reports)
            if self.device == "cpu" and os.environ.get("VALIDATE") == "true" and code == 0:
                cache = Path(staging, "precompile")
                cache.mkdir()
                for name in CACHE_FILES:
                    session.copy(cache / name, f"{VALIDATION_WORK}/precompile/{name}", upload=False)
                check_cache(cache)
                cache.rename(self.root / "precompile")

    def collect(self, reports):
        """Print the workload's progress and test output, unpack the reports, return the exit code.

        A validation job works over the pod's SSH: send() runs while the pod takes SSH, and receive() brings
        the reports to reports."""
        if not self.root:
            reports.mkdir(parents=True, exist_ok=True)
        shown = pod = boot = ""
        printed = deadline = 0
        placed = time.time() + 60 * (self.pending or 0)
        while True:
            state = self.api("GET", self.workload, allow=(404,))
            if not state or state["phase"] in {"Stopped", "Failed", "Succeeded"}:
                raise RuntimeError(f"Workload {self.name} ended before the tests: {state and state['phase']}")
            status = f"{state['phase']} {state.get('message') or ''}".strip()
            pods = state.get("pods") or []
            lines = []
            running = pods and "Running" in (state["phase"], pods[0].get("phase"))
            if (
                running
                and self.root
                and not (state["phase"] == pods[0].get("phase") == "Running" and pods[0].get("sshCommand"))
            ):
                deadline = deadline or time.time() + 15 * 60
                status += " (waiting for SSH)"
            elif running:
                if pod and pods[0]["podId"] != pod:
                    raise RuntimeError(f"The pod {pod} was replaced during the tests")
                if not pod:  # The pod limits the tests; this limits a pod that never reports their end.
                    deadline = time.time() + (int(os.environ["TIMEOUT_MINUTES"]) + 15) * 60
                    if self.unsent:
                        self.send(pods[0]["podId"])
                pod = pods[0]["podId"]
                logs = f"{self.workload}/pods/{quote(pod, safe='')}/logs?tailLines="
                try:
                    lines = self.api("GET", logs + "4000").get("logs") or []
                    done = [line for line in lines if line.startswith("AKLR_DONE ")]
                    if done and not self.root:  # Read back far enough for every inline chunk.
                        lines = self.api("GET", logs + str(int(done[0].split()[2]) + 4000))["logs"]
                except OSError as error:  # HTTP 500 until the container has started
                    if getattr(error, "code", 0) in {401, 403}:
                        raise
                    status += f" (pod log: {error})"
            elif pods and pods[0].get("hostIP"):
                # On its node, the queue behind it: this limits an image that never arrives.
                deadline = deadline or time.time() + 60 * 60
            elif self.pending is not None and time.time() > placed:
                raise NoGpu(f"no node took the pod in {self.pending} minutes: {status}")
            if status != shown:
                print(f"⏳ Workload {self.name}: {status}")
                shown = status
            chunks = []
            diagnostics = []
            for line in lines:
                if match := re.fullmatch(r"test (\d+) (\d+) \| ?(.*)", line):
                    if boot and match[1] != boot:
                        raise RuntimeError("The pod's container restarted during the tests")
                    boot = match[1]
                    number = int(match[2])
                    if number > printed:
                        if number > printed + 1:
                            print(f"::warning::{number - printed - 1} lines of the pod's log were lost")
                        print(match[3])
                        printed = number
                elif line.startswith("AKLR_DATA "):
                    chunks.append(base64.b64decode(line[10:], validate=True))
                elif line.startswith("AKLR_DIAG "):
                    diagnostics.append(line[10:])
                elif line.startswith("AKLR_DONE "):
                    _, code, _, checksum = line.split()
                    if self.root:
                        self.receive(pod, reports, checksum, int(code))
                        return int(code)
                    archive = b"".join(chunks)
                    if hashlib.sha256(archive).hexdigest() != checksum:
                        raise ValueError("The pod's log did not return the reports whole")
                    subprocess.run(["tar", "-xzC", str(reports)], input=archive, check=True)
                    # Later steps print and upload the reports: a link would hand them the runner's files.
                    for link in [path for path in reports.rglob("*") if path.is_symlink()]:
                        link.unlink()
                    return int(code)
                elif line.startswith("AKLR_ERROR "):
                    if diagnostics:
                        print("::group::What the tests left in /dev/shm before the container restarted")
                        print("\n".join(diagnostics))
                        print("::endgroup::")
                    raise RuntimeError(f"The pod failed: {line[11:]}")
            if deadline and time.time() > deadline:
                raise RuntimeError(
                    f"Workload {self.name} ran out of time, {status}; its log ends: {lines[-3:]}"
                )
            time.sleep(8)

    @staticmethod
    def run_in_pod(validation=False):
        """Run the test script on the tested commit and write the pod's side of the log."""
        try:
            started = DIAGNOSTICS / "started"
            if started.exists():
                print_diagnostics()
                raise RuntimeError("the container restarted during the tests")
            (DIAGNOSTICS / "reports").mkdir(parents=True, exist_ok=True)
            started.touch()
            threading.Thread(target=record_memory, args=(DIAGNOSTICS / "memory.log",), daemon=True).start()
            work = VALIDATION_WORK if validation else Path(tempfile.mkdtemp())
            (work / "src").mkdir(parents=True)
            (work / "test.sh").write_bytes(base64.b64decode(os.environ["AKLR_SCRIPT"]))
            reports = DIAGNOSTICS / "reports"
            tests = subprocess.Popen(
                'git init -q . && git fetch -q --tags "$AKLR_REPO" "$AKLR_COMMIT" && '
                'git checkout -q --detach "$AKLR_COMMIT" && '
                # timeout leads a process group: what the tests left in it would hold the output open.
                # dash's kill takes the signal only as -s here.
                '{ timeout -k 60s "${TIMEOUT_MINUTES}m" bash ../test.sh & wait $!; code=$?; '
                "kill -s KILL -- -$! 2> /dev/null; exit $code; }",
                shell=True,
                cwd=work / "src",
                # Unbuffered: what the tests print reaches the log before a restart can take it.
                env=dict(os.environ, REPORTS=str(reports), PYTHONUNBUFFERED="1"),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
            )
            # A restarted container runs the tests again from line 1: its start time tells them apart.
            boot = int(time.time())
            with (DIAGNOSTICS / "test.log").open("w") as copy:
                for number, line in enumerate(tests.stdout, 1):
                    print(f"test {boot} {number} | {line.rstrip()}")
                    copy.write(line)
                    copy.flush()
            code = tests.wait() & 255
            archive = Path(shutil.make_archive(str(work / "reports"), "gztar", reports))
            if validation:  # receive() fetches the archive over SSH: the log carries its sha256
                with archive.open("rb") as stream:
                    print("AKLR_DONE", code, 0, hashlib.file_digest(stream, "sha256").hexdigest())
            else:
                archive = archive.read_bytes()
                # shortcut: the reports ride the pod's log after the test output, and the node rotates that
                # log (10 MiB by default): fine while the output plus 1.35 times the reports stay below
                # that, use object storage beyond.
                chunks = [archive[start : start + 3072] for start in range(0, len(archive), 3072)]
                for chunk in chunks:
                    print("AKLR_DATA", base64.b64encode(chunk).decode())
                print("AKLR_DONE", code, len(chunks), hashlib.sha256(archive).hexdigest())
        except Exception as error:
            print(f"AKLR_ERROR {error!r}")
        # A Deployment restarts a command that exits, which would run the tests again.
        while True:
            time.sleep(3600)


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)  # both logs are followed live
    if sys.argv[1] == "pod":
        Deployment.run_in_pod(sys.argv[2:] == ["validation"])
    elif sys.argv[1] == "delete":
        deployment = Deployment()
        try:
            deployment.delete()
        finally:
            if deployment.device in {"cpu", "gpu"}:  # a validation job: the SSH keys a cancelled one left
                deployment.revoke()
    elif os.environ.get("JOB_DEVICE"):
        sys.exit(Deployment().validate(Path(sys.argv[1]).read_text()))
    else:
        deployment = Deployment()
        reports = Path(os.environ["RUNNER_TEMP"], "gpu-reports")
        try:
            deployment.create(Path(sys.argv[1]).read_text())
            sys.exit(deployment.collect(reports))
        except NoGpu as error:
            sys.exit(report_no_gpu(error, reports))
        except Exception as error:
            report_failure(error, reports)
            raise
