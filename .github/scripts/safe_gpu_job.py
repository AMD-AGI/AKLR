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
import tempfile
import threading
import time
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


class Deployment:
    # Here, not repository variables: a fork's pull request reads none.
    URL = "https://global.primus-safe.amd.com/api/v1/workloads"
    # SaFE's certificate is signed by AMD's own CA.
    CA_URLS = (
        "https://raw.githubusercontent.com/AMD-AGI/Primus-SaFE/main/Scripts/setup-certs/amd-root-ca.crt",
        "https://raw.githubusercontent.com/AMD-AGI/Primus-SaFE/main/Scripts/setup-certs/amd-issuing-ca.crt",
    )
    # How long a request is tried again while SaFE cannot be reached or answers a transient error:
    # longer than a DNS or gateway outage, which would otherwise fail a job that waited hours for a
    # node and leave its workload to take one.
    RETRY_SECONDS = 600
    # SHA-256 of the two certificates (DER): what the download must hold, and nothing else. The URLs
    # follow a branch, and whoever changes it would otherwise choose which server receives the key.
    CA_SHA256 = {
        "747d15a5638904b098ee1c8d0430ab37e7a9f2d2d7a4c2c9cbcd7e896e0532c4",  # AMD Corporate Root CA
        "c1699315e5cf6e46a00154ef760e398570dea6487ddf4ad0139ff470767bd0b4",  # AMD-com Issuing CA
    }
    WORKSPACE = "crusoe-hyperloom-cicd"
    RESOURCES = dict(
        replica=1, gpu="8", cpu="96", memory="512Gi", sharedMemory="64Gi", ephemeralStorage="300Gi"
    )

    def __init__(self):
        env = os.environ
        # SAFE_JOB_NAME tells a matrix job's legs apart: they share GITHUB_JOB.
        job = env.get("SAFE_JOB_NAME") or env["GITHUB_JOB"]
        self.name = f"aklr-{env['GITHUB_RUN_ID']}-{env['GITHUB_RUN_ATTEMPT']}-{job}"
        self.http = build_opener(HTTPSHandler(context=ssl.create_default_context(cadata=self.certificates())))

    def certificates(self):
        """The CA certificates, downloaded once a job: the step that deletes the workload reads the
        copy the step that created it left, and needs no other host than SaFE."""
        kept = Path(os.environ["RUNNER_TEMP"], "safe-ca.crt")
        if kept.is_file() and (certs := self.pinned(kept.read_text())):
            return certs
        fetch = ["curl", "-fsSL", "--proto", "=https", "--proto-redir", "=https", *self.CA_URLS]
        deadline = time.monotonic() + self.RETRY_SECONDS
        for retry in range(1 << 30):
            try:
                certs = subprocess.check_output(fetch, text=True)
                break
            except subprocess.CalledProcessError:
                if time.monotonic() > deadline:
                    raise
            time.sleep(min(2**retry, 30))
        certs = self.pinned(certs)
        if not certs:
            raise ValueError(f"{self.CA_URLS} no longer hold the certificates of CA_SHA256")
        # Renamed into place: a killed step leaves no half of a file for the next one.
        partial = kept.with_name(f"{kept.name}.{os.getpid()}")
        partial.write_text(certs)
        partial.replace(kept)
        return certs

    @classmethod
    def pinned(cls, certs):
        """The two pinned certificates written again from the bytes that were hashed, or None when
        the text holds any other set: OpenSSL never reads the text itself, where it could find a
        certificate this did not."""
        blocks = re.findall(r"-----BEGIN CERTIFICATE-----.+?-----END CERTIFICATE-----", certs, re.DOTALL)
        try:
            found = {hashlib.sha256(der).hexdigest(): der for der in map(ssl.PEM_cert_to_DER_cert, blocks)}
        except ValueError:  # not base64
            return None
        if found.keys() != cls.CA_SHA256:
            return None
        return "".join(ssl.DER_cert_to_PEM_cert(found[digest]) for digest in sorted(found))

    def api(self, method, suffix="", payload=None, allow=()):
        request = Request(self.URL + suffix, method=method, data=payload and json.dumps(payload).encode())
        request.add_header("Content-Type", "application/json")
        # Unredirected: a redirect never receives the key.
        request.add_unredirected_header("Authorization", "Bearer " + os.environ["USER_APIKEY"])
        deadline = time.monotonic() + self.RETRY_SECONDS
        for retry in range(1 << 30):
            try:
                with self.http.open(request, timeout=60) as response:
                    return json.loads(response.read() or "{}")
            except HTTPError as error:
                reason = error.read().decode(errors="replace")[:500]
                # A 404 without SaFE's errorCode is a gateway's: the workload may still be there.
                gateway = error.code == 404 and "errorCode" not in reason
                # A status the caller expects is its answer, never an outage to wait out.
                expected = error.code in allow and not gateway
                transient = not expected and (gateway or error.code in {408, 429} or error.code >= 500)
                # 409 on a retry: the first try had arrived.
                if expected or (not transient and error.code == 409 and retry):
                    return None
                if not transient or time.monotonic() > deadline:
                    error.msg = f"{error.msg} from {method} {suffix or self.name}: {reason}"
                    raise
                failure = f"HTTP {error.code}"
            # HTTPException: the connection dropped during the answer
            except (OSError, HTTPException) as error:
                if time.monotonic() > deadline:
                    raise
                failure = repr(error)
            if not retry:
                print(
                    f"::warning::SaFE did not answer {method} ({failure}), retrying for {self.RETRY_SECONDS} s"
                )
            time.sleep(min(2**retry, 30))

    def create(self, script):
        env = os.environ
        source = base64.b64encode(Path(__file__).read_bytes()).decode()
        command = f'f=$(mktemp) && echo {source} | base64 -d > "$f" && exec python3 "$f" pod'
        passed = {name: env[name] for name in env.get("PASS_ENV", "").split() if name in env}
        # off: no workspace volume (ci.yaml); readonly: /shared_nfs read-only, e.g. the e2e weights.
        storage = env.get("SAFE_WORKSPACE_STORAGE", "off")
        if storage not in {"off", "readonly"}:
            raise ValueError(f"SAFE_WORKSPACE_STORAGE must be off or readonly, not {storage!r}")
        limit = env.get("SAFE_TIMEOUT_MINUTES", "480")
        if not limit.isdigit() or int(limit) <= 0:
            raise ValueError(f"SAFE_TIMEOUT_MINUTES must be a positive number of minutes, not {limit!r}")
        # The weights and host-side tables of a large model outgrow the default, e.g. e2e perf's.
        memory = env.get("SAFE_MEMORY", self.RESOURCES["memory"])
        if not re.fullmatch(r"[1-9][0-9]*(Gi|Ti)", memory):
            raise ValueError(f"SAFE_MEMORY must be a whole number of Gi or Ti, not {memory!r}")
        payload = dict(
            workloadId=self.name,
            displayName=self.name,
            workspaceId=self.WORKSPACE,
            groupVersionKind={"kind": "Deployment", "version": "v1"},
            resources=[dict(self.RESOURCES, memory=memory)],
            images=[env["IMAGE"]],
            useWorkspaceStorage=storage != "off",
            workspaceStorageReadOnly=storage == "readonly",
            entryPoints=[base64.b64encode(command.encode()).decode()],
            priority={"medium": 1, "high": 2}[env["AKLR_GPU_PRIORITY"]],
            # SaFE counts from the dispatch, the wait for a node included, and the pod limits the
            # tests itself: this only stops a Deployment no job deleted, at the job's own limit.
            timeout=int(limit) * 60,
            # The unit tests leave the GPUs idle for longer than the workspace lets a workload be.
            lowUtilizationExempt=True,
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
        self.api("POST", payload=payload)
        # SaFE answers 404 for the first moments after it accepts a workload.
        for _ in range(30):
            if self.api("GET", "/" + self.name, allow=(404,)):
                break
            time.sleep(2)
        print(f"🚀 Workload {self.name} in {env['IMAGE']} at {env['AKLR_GPU_PRIORITY']} priority")

    def delete(self):
        # Twice: SaFE does not see a workload for the first moments after it accepts one, and
        # answers a DELETE the same with or without it.
        for wait in (5, 0):
            self.api("DELETE", "/" + self.name)
            time.sleep(wait)
        print(f"🧹 Deleted the workload {self.name}")

    def collect(self, reports):
        """Print the workload's progress and test output, unpack the reports, return the exit code."""
        reports.mkdir(parents=True, exist_ok=True)
        shown = pod = boot = ""
        printed = deadline = 0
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
                    # HTTP 500 until the container has started: the next round asks again, and sees
                    # a pod that failed or was replaced meanwhile.
                    answer = self.api("GET", logs + "4000", allow=(500,))
                    if answer is None:
                        status += " (pod log: HTTP 500, not there yet)"
                    lines = (answer or {}).get("logs") or []
                    done = [line for line in lines if line.startswith("AKLR_DONE ")]
                    if done:  # the pod's last line: read again, far enough back for every chunk
                        lines = self.api("GET", logs + str(int(done[0].split()[2]) + 4000))["logs"]
                except OSError as error:  # SaFE out of reach for longer than RETRY_SECONDS
                    if getattr(error, "code", 0) in {401, 403}:
                        raise
                    status += f" (pod log: {error})"
            elif pods and pods[0].get("hostIP"):
                # On its node, the queue behind it: this limits an image that never arrives.
                deadline = deadline or time.time() + 60 * 60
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
        deployment.create(Path(sys.argv[1]).read_text())
        sys.exit(deployment.collect(Path(os.environ["RUNNER_TEMP"], "gpu-reports")))
