# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import base64
import hashlib
import json
import os
import re
import shlex
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import HTTPSHandler, Request, build_opener

# /dev/shm is the pod's, not the container's: what the tests leave here outlives a restarted container.
DIAGNOSTICS = Path("/dev/shm/aklr-diagnostics")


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


def report_failure(error, reports):
    """Leave why the job failed outside its tests (the pod replaced, the reports cut short) where its later steps
    look; the traceback still follows."""
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "FAILED").write_text(f"{error}\n")


class Deployment:
    # Here, not repository variables: a fork's pull request reads none.
    URL = "https://global.primus-safe.amd.com/api/v1"
    # SaFE's certificate is signed by AMD's own CA.
    CA_URLS = (
        "https://raw.githubusercontent.com/AMD-AGI/Primus-SaFE/main/Scripts/setup-certs/amd-root-ca.crt",
        "https://raw.githubusercontent.com/AMD-AGI/Primus-SaFE/main/Scripts/setup-certs/amd-issuing-ca.crt",
    )
    # What `ssh-keyscan -p 2222 -t rsa global.primus-safe.amd.com` prints: the gateway of every pod's shell.
    GATEWAY_KEY = (
        "[global.primus-safe.amd.com]:2222 "
        "ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAACAQCrLijLW7cvxIc2OnBOv6F+vjuryr8184LEucG9UdYUaNc1DIanXbUVXRiqsHlvlnybdDRTU8yyE7mspIqu1jMkZJX7WLKTKNoyivbzY5oKPvzTQUX1EjQ5DahyD4qZD1i8EdKidvv4+Sk2p0kyjAockQ+SyEp+g2aBU2FUU1sinfgGZpDbEVZkx6/3lp/12c74FLuE6IGe2Q4YdZIOWtcxn7/pIPf9DlUCe99Z9//L36pnRbFHMrnIaiY6d9U+K17yMaF9HTT9zX3IprlwROa26sGhSYZgJyMLEWUn8suga3GzZqCbvsbvqJNFvCzoiGL1M0eR3omdtIfmfSMQ1vogQgQvxl18NH0RXzn4UF4MvMUxlgID5wR7TkTls1otynoegi7boDoC1/QouEGBUs6B+ZTe2c8OeFCUD6XmkpsCPCpWjeiwnMAGty5JFNFLO9x0gpwWTs2VSPdAZqGgxJfHRr35HvSGq5fLbjEQ8OKwAd2AL0Ipfo7Iu7+JjVrP20D/d2W0OG99j7GTZZto3NPVqvoUTekHVAcI8I4rWM7OfKT4BmJuqPVEQkFWutP4r0IVCKWoCuAZaC1C4vkDaHv2JaxQzztndGefcgMXPmUx+zEqPruQPulaSCk3Jt9KfKsAVbOZ2KFCf71vj8SMPSok7LhYIx/sR4FuO7d/3bVbrQ=="
    )
    # The pod's directory a job's files are sent to (JOB_SEND) or left in for the runner (JOB_RECEIVE).
    FILES = "/tmp/aklr-files"
    WORKSPACE = "crusoe-hyperloom-cicd"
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
        fetch = ["curl", "-fsSL", "--retry", "3", "--proto", "=https", "--proto-redir", "=https"]
        certs = subprocess.check_output([*fetch, *self.CA_URLS], text=True)
        self.http = build_opener(HTTPSHandler(context=ssl.create_default_context(cadata=certs)))

    def api(self, method, suffix="", payload=None, allow=(), of="workloads"):
        request = Request(
            f"{self.URL}/{of}{suffix}", method=method, data=payload and json.dumps(payload).encode()
        )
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
        env = os.environ
        source = base64.b64encode(Path(__file__).read_bytes()).decode()
        command = f'f=$(mktemp) && echo {source} | base64 -d > "$f" && exec python3 "$f" pod'
        passed = {name: env[name] for name in env.get("PASS_ENV", "").split() if name in env}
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
        resources = self.CPU_RESOURCES if env.get("SAFE_DEVICE") == "cpu" else self.RESOURCES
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
                # The pod has RESOURCES' 96 CPUs, SGLang binds each GPU to its share of the node's.
                SGLANG_SET_CPU_AFFINITY="0",
            ),
        )
        if own:
            # The unit tests leave the GPUs idle for longer than the workspace lets a workload be.
            payload["lowUtilizationExempt"] = True
        else:
            # SaFE removes it from the queue five minutes after the job gives up, should no job delete it.
            payload["pendingTimeout"] = (self.pending + 5) * 60
        self.api("POST", payload=payload)
        # SaFE answers 404 for the first moments after it accepts a workload.
        for _ in range(30):
            if self.api("GET", "/" + self.name, allow=(404,)):
                break
            time.sleep(2)
        priority = env["AKLR_GPU_PRIORITY"] if own else "default"
        print(f"🚀 Workload {self.name} in {workspace}, {env['IMAGE']} at {priority} priority")

    def delete(self):
        # Twice: SaFE does not see a workload for the first moments after it accepts one, and
        # answers a DELETE the same with or without it.
        for wait in (5, 0):
            self.api("DELETE", "/" + self.name)
            time.sleep(wait)
        print(f"🧹 Deleted the workload {self.name}")

    @contextmanager
    def shell(self):
        """The command that runs what follows it in the pod, under a key SaFE knows only meanwhile."""
        with tempfile.TemporaryDirectory() as directory:
            key, known_hosts = Path(directory, "key"), Path(directory, "known_hosts")
            known_hosts.write_text(self.GATEWAY_KEY + "\n")
            subprocess.run(
                ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", self.name, "-f", str(key)], check=True
            )
            public = key.with_suffix(".pub").read_text().strip()
            options = ["BatchMode=yes", "IdentitiesOnly=yes", "StrictHostKeyChecking=yes"]
            options.append(f"UserKnownHostsFile={known_hosts}")
            self.api(
                "POST", payload=dict(name=self.name, description=self.name, publicKey=public), of="publickeys"
            )
            try:
                (pod,) = self.api("GET", "/" + self.name)["pods"]
                yield [
                    *shlex.split(pod["sshCommand"]),
                    *("-i", str(key)),
                    *(part for option in options for part in ("-o", option)),
                ]
            finally:
                for known in self.api("GET", "?limit=100", of="publickeys")["items"]:
                    if known.get("publicKey", "").strip() == public:
                        self.api("DELETE", f"/{known['id']}", of="publickeys")

    def copy(self, source, destination, upload):
        """Copy a directory's files into or out of the pod; destination appears only once whole."""
        for _ in range(6):  # the gateway ends about one stream in four early, with success: gzip notices
            with self.shell() as shell:
                pack = ["tar", "-czC", source, "."]
                part = f"{destination}.part"
                unpack = [
                    "sh",
                    "-c",
                    f"rm -rf {part} && mkdir {part} && tar -xzC {part} && mv {part} {destination}",
                ]
                sender, receiver = (
                    (pack, [*shell, shlex.join(unpack)]) if upload else ([*shell, shlex.join(pack)], unpack)
                )
                with subprocess.Popen(sender, stdout=subprocess.PIPE) as sending:
                    received = subprocess.run(receiver, stdin=sending.stdout, check=False)
                if not (sending.returncode or received.returncode):
                    return
            time.sleep(10)
        raise RuntimeError(f"cannot copy {source} to {destination}, {'into' if upload else 'out of'} the pod")

    def collect(self, reports):
        """Print the workload's progress and test output, unpack the reports, return the exit code."""
        reports.mkdir(parents=True, exist_ok=True)
        shown = pod = boot = ""
        printed = deadline = 0
        placed = time.time() + 60 * (self.pending or 0)
        files, wanted = os.environ.get("JOB_SEND"), os.environ.get("JOB_RECEIVE")
        while True:
            state = self.api("GET", "/" + self.name, allow=(404,))
            if not state or state["phase"] in {"Stopped", "Failed", "Succeeded"}:
                raise RuntimeError(f"Workload {self.name} ended before the tests: {state and state['phase']}")
            status = f"{state['phase']} {state.get('message') or ''}".strip()
            pods = state.get("pods") or []
            lines = []
            if pods and "Running" in (state["phase"], pods[0].get("phase")):
                if pod and pods[0]["podId"] != pod:
                    raise RuntimeError(f"The GPU pod {pod} was replaced during the tests")
                if not pod:  # The pod limits the tests; this limits a pod that never reports their end.
                    deadline = time.time() + (int(os.environ["TIMEOUT_MINUTES"]) + 15) * 60
                pod = pods[0]["podId"]
                logs = f"/{self.name}/pods/{quote(pod, safe='')}/logs?tailLines="
                try:
                    lines = self.api("GET", logs + "4000").get("logs") or []
                    done = [line for line in lines if line.startswith("AKLR_DONE ")]
                    if done:  # the pod's last line: read again, far enough back for every chunk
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
            if files and lines:  # the container runs
                self.copy(files, self.FILES, upload=True)
                files = None
            if status != shown:
                print(f"⏳ Workload {self.name}: {status}")
                shown = status
            chunks = []
            diagnostics = []
            for line in lines:
                if match := re.fullmatch(r"test (\d+) (\d+) \| ?(.*)", line):
                    if boot and match[1] != boot:
                        raise RuntimeError("The GPU pod's container restarted during the tests")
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
                    archive = b"".join(chunks)
                    if hashlib.sha256(archive).hexdigest() != checksum:
                        raise ValueError("The pod's log did not return the reports whole")
                    subprocess.run(["tar", "-xzC", str(reports)], input=archive, check=True)
                    # Later steps print and upload the reports: a link would hand them the runner's files.
                    for link in [path for path in reports.rglob("*") if path.is_symlink()]:
                        link.unlink()
                    if wanted and code == "0":
                        self.copy(self.FILES, wanted, upload=False)
                    return int(code)
                elif line.startswith("AKLR_ERROR "):
                    if diagnostics:
                        print("::group::What the tests left in /dev/shm before the container restarted")
                        print("\n".join(diagnostics))
                        print("::endgroup::")
                    raise RuntimeError(f"The GPU pod failed: {line[11:]}")
            if deadline and time.time() > deadline:
                raise RuntimeError(
                    f"Workload {self.name} ran out of time, {status}; its log ends: {lines[-3:]}"
                )
            time.sleep(8)

    @staticmethod
    def run_in_pod():
        """Run the test script on the tested commit and write the pod's side of the log."""
        try:
            started = DIAGNOSTICS / "started"
            if started.exists():
                print_diagnostics()
                raise RuntimeError("the container restarted during the tests")
            (DIAGNOSTICS / "reports").mkdir(parents=True, exist_ok=True)
            started.touch()
            threading.Thread(target=record_memory, args=(DIAGNOSTICS / "memory.log",), daemon=True).start()
            work = Path(tempfile.mkdtemp())
            (work / "src").mkdir()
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
            archive = Path(shutil.make_archive(str(work / "reports"), "gztar", reports)).read_bytes()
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
        Deployment.run_in_pod()
    elif sys.argv[1] == "delete":
        Deployment().delete()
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
