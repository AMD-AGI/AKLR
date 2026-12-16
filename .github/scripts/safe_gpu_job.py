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
from collections import Counter
from fractions import Fraction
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
    """No node had the GPUs free, or none took the pod in time: the job is NOT_RUN, not failed."""


def report_no_gpu(error, reports):
    """Leave why no GPU ran the job where the job's later steps look, and give EX_TEMPFAIL."""
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "NOT_RUN").write_text(f"{error}\n")
    print(f"::warning::NOT_RUN, {error}")
    return 75


class Deployment:
    # Here, not repository variables: a fork's pull request reads none.
    URL = "https://global.primus-safe.amd.com/api/v1/workloads"
    NODES = "https://global.primus-safe.amd.com/api/v1/nodes"
    WORKSPACES = "https://global.primus-safe.amd.com/api/v1/workspaces"
    # SaFE's certificate is signed by AMD's own CA.
    CA_URLS = (
        "https://raw.githubusercontent.com/AMD-AGI/Primus-SaFE/main/Scripts/setup-certs/amd-root-ca.crt",
        "https://raw.githubusercontent.com/AMD-AGI/Primus-SaFE/main/Scripts/setup-certs/amd-issuing-ca.crt",
    )
    WORKSPACE = "crusoe-hyperloom-cicd"
    RESOURCES = dict(
        replica=1, gpu="8", cpu="96", memory="512Gi", sharedMemory="64Gi", ephemeralStorage="300Gi"
    )

    def __init__(self):
        env = os.environ
        # SAFE_JOB_NAME tells a matrix job's legs apart: they share GITHUB_JOB.
        job = env.get("SAFE_JOB_NAME") or env["GITHUB_JOB"]
        self.name = f"aklr-{env['GITHUB_RUN_ID']}-{env['GITHUB_RUN_ATTEMPT']}-{job}"
        fetch = ["curl", "-fsSL", "--retry", "3", "--proto", "=https", "--proto-redir", "=https"]
        certs = subprocess.check_output([*fetch, *self.CA_URLS], text=True)
        self.http = build_opener(HTTPSHandler(context=ssl.create_default_context(cadata=certs)))

    def api(self, method, suffix="", payload=None, allow=(), url=None):
        request = Request(
            (url or self.URL) + suffix, method=method, data=payload and json.dumps(payload).encode()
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

    def pick_workspace(self, gpus):
        """The workspace the pod goes to. A job that names SAFE_WORKSPACES, in the order it prefers them, looks at what
        is free first, as the shepherd's campaigns do: the first workspace with a node that has the GPUs free takes
        the pod. None has: SAFE_FREE_WAIT_MINUTES (default 0) of looking again every two minutes, which holds no
        place in any queue, then NoGpu: the pod is never asked for, so it never waits in a workspace others work in.
        A job that also names SAFE_QUEUE_IN, one of those workspaces, asks for the pod there instead of giving up and
        waits in its queue (SAFE_PENDING_MINUTES): a workspace whose nodes are held whole by long pods has no free
        GPUs at any one look, and the first node a pod frees goes to the pod that waits."""
        env = os.environ
        queue = env.get("SAFE_QUEUE_IN", "")
        if "SAFE_WORKSPACES" not in env:
            if queue:
                raise ValueError("SAFE_QUEUE_IN must be one of SAFE_WORKSPACES")
            return self.WORKSPACE
        names = [name for name in env["SAFE_WORKSPACES"].split(",") if name]
        wait = env.get("SAFE_FREE_WAIT_MINUTES", "0")
        if not names or not wait.isdigit():
            raise ValueError(
                "SAFE_WORKSPACES must list workspaces, SAFE_FREE_WAIT_MINUTES a number of minutes"
            )
        if queue and queue not in names:
            raise ValueError(f"SAFE_QUEUE_IN must be one of SAFE_WORKSPACES, not {queue!r}")
        deadline = time.time() + int(wait) * 60
        while True:
            free = {}
            for name in names:
                nodes = self.api(
                    "GET", f"?workspaceId={quote(name, safe='')}&available=true&limit=200", url=self.NODES
                )
                # A node reports what is free of it now: what its workloads and the system hold is not.
                free[name] = max(
                    (
                        int((node.get("availResources") or {}).get("amd.com/gpu") or 0)
                        for node in nodes.get("items") or []
                    ),
                    default=0,
                )
                if free[name] >= gpus:
                    print(f"📍 {name} has a node with {free[name]} GPUs free, the job needs {gpus}")
                    return name
            if time.time() >= deadline:
                seen = ", ".join(f"{name} {count}" for name, count in free.items())
                if queue:
                    print(
                        f"⏳ no node of {', '.join(names)} has {gpus} GPUs free ({seen}): the pod waits in {queue}"
                    )
                    return queue
                raise NoGpu(
                    f"no node of {', '.join(names)} has {gpus} GPUs free at {time.strftime('%H:%M', time.gmtime())} UTC"
                    f" (the most free on one node: {seen})"
                )
            time.sleep(120)

    def probe(self):
        """What this runner's key sees of the workspaces a job may use and of the CI one: SaFE's answer to a read of
        the nodes and of the workspace itself, for each. Nothing is submitted. Returns the lines it printed."""
        names = [name for name in os.environ.get("SAFE_WORKSPACES", "").split(",") if name] + [self.WORKSPACE]
        lines = []
        for name in names:
            quoted = quote(name, safe="")
            for what, url, suffix in (
                ("nodes", self.NODES, f"?workspaceId={quoted}&limit=200"),
                ("workspace", self.WORKSPACES, f"/{quoted}"),
                ("workloads", None, f"?workspaceId={quoted}&limit=500"),
            ):
                try:
                    answer = self.api("GET", suffix, url=url)
                except HTTPError as error:
                    lines.append(f"{name} {what}: HTTP {error.code} {error.msg}")
                    continue
                if what == "nodes":
                    free = [
                        int((node.get("availResources") or {}).get("amd.com/gpu") or 0)
                        for node in answer.get("items") or []
                    ]
                    lines.append(f"{name} nodes: HTTP 200, {len(free)} nodes, free GPUs per node {free}")
                elif what == "workloads":
                    # how many workloads of which size are in it: what is asked of the workspace, nobody's name
                    sizes = Counter()
                    for workload in answer.get("items") or []:
                        resource = workload.get("resources")
                        resource = (
                            resource[0] if isinstance(resource, list) and resource else resource
                        ) or {}
                        resource = resource if isinstance(resource, dict) else {}
                        sizes[(workload.get("phase"), resource.get("gpu"), resource.get("replica"))] += 1
                    lines.append(
                        f"{name} workloads: HTTP 200, {sum(sizes.values())} in all, by (phase, GPUs, replicas)"
                        f" {sorted(sizes.items(), key=str)[:16]}"
                    )
                else:
                    total, avail = (answer.get(quota) or {} for quota in ("totalQuota", "availQuota"))
                    lines.append(
                        f"{name} workspace: HTTP 200, {answer.get('phase')}, GPUs {avail.get('amd.com/gpu')} free"
                        f" of {total.get('amd.com/gpu')} by its quota"
                    )
                    # what decides whether a pod waiting in it may displace a running one
                    found = {}
                    for key, value in answer.items():
                        if re.search("preempt|queue", key, re.I):
                            found[key] = value
                        elif isinstance(value, dict):
                            found.update(
                                {
                                    f"{key}.{inner}": v
                                    for inner, v in value.items()
                                    if re.search("preempt|queue", inner, re.I)
                                }
                            )
                    lines.append(
                        f"{name} workspace settings: {found or 'no field names preempt or queue'}; fields {sorted(answer)}"
                    )
                    shown = (
                        "accessPolicy scopes flavorId gpuProduct isDefault external usedQuota poolUsedQuota"
                        " currentNodeCount targetNodeCount usedNodeCount abnormalNodeCount abnormalQuota"
                    ).split()
                    lines.append(
                        f"{name} workspace values: "
                        + str({key: str(answer[key])[:200] for key in shown if key in answer})
                    )
        print("\n".join(lines))
        if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(summary, "a") as output:
                output.write("What this runner's SaFE key sees:\n\n```\n" + "\n".join(lines) + "\n```\n")
        return lines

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
        # A job that needs fewer GPUs asks SaFE for those and their share of the node's CPUs and memory, not the
        # whole node: a node with two GPUs free takes it, where a whole node's request waits for eight.
        gpus = env.get("SAFE_GPUS", self.RESOURCES["gpu"])
        if not re.fullmatch(r"[1-8]", gpus):
            raise ValueError(f"SAFE_GPUS must be a number of GPUs from 1 to 8, not {gpus!r}")
        share = Fraction(int(gpus), int(self.RESOURCES["gpu"]))
        # The weights and host-side tables of a large model outgrow the default, e.g. e2e perf's.
        memory = env.get("SAFE_MEMORY", f"{int(int(self.RESOURCES['memory'][:-2]) * share)}Gi")
        if not re.fullmatch(r"[1-9][0-9]*(Gi|Ti)", memory):
            raise ValueError(f"SAFE_MEMORY must be a whole number of Gi or Ti, not {memory!r}")
        resources = dict(
            self.RESOURCES,
            gpu=gpus,
            cpu=str(int(int(self.RESOURCES["cpu"]) * share)),
            memory=memory,
            sharedMemory=f"{int(int(self.RESOURCES['sharedMemory'][:-2]) * share)}Gi",
        )
        workspace = self.pick_workspace(int(gpus))
        payload = dict(
            workloadId=self.name,
            displayName=self.name,
            workspaceId=workspace,
            groupVersionKind={"kind": "Deployment", "version": "v1"},
            resources=[resources],
            images=[env["IMAGE"]],
            useWorkspaceStorage=storage != "off",
            workspaceStorageReadOnly=storage == "readonly",
            entryPoints=[base64.b64encode(command.encode()).decode()],
            priority={"medium": 1, "high": 2}[env["AKLR_GPU_PRIORITY"]],
            # SaFE counts from the start of the workload, the wait in the queue not included, and the pod limits the
            # tests itself: this only stops a Deployment no job deleted, at the job's own limit.
            timeout=int(limit) * 60,
            env=dict(
                passed,
                TIMEOUT_MINUTES=env["TIMEOUT_MINUTES"],
                AKLR_REPO=f"{env['GITHUB_SERVER_URL']}/{env['GITHUB_REPOSITORY']}",
                AKLR_COMMIT=env["GITHUB_SHA"],
                AKLR_SCRIPT=base64.b64encode(script.encode()).decode(),
                # The pod has a share of the node's CPUs, SGLang binds each GPU to its share of the node's.
                SGLANG_SET_CPU_AFFINITY="0",
            ),
        )
        # The unit tests leave the GPUs idle for longer than the workspace lets a workload be: this workspace lets this
        # job off. The others' limits stand, as for anyone who works there.
        if workspace == self.WORKSPACE:
            payload["lowUtilizationExempt"] = True
        else:
            # Where people develop the job asks as they do, with the default priority of 0: it does not go ahead of
            # a pod that waits there for a node.
            payload["priority"] = 0
        # A job that waits for a node for SAFE_PENDING_MINUTES leaves the wait to SaFE too, five minutes later than the
        # job's own, so a pod that nobody deletes, a runner lost, is stopped and removed from the queue.
        if env.get("SAFE_PENDING_MINUTES", "").isdigit():
            payload["pendingTimeout"] = (int(env["SAFE_PENDING_MINUTES"]) + 5) * 60
        self.api("POST", payload=payload)
        # SaFE answers 404 for the first moments after it accepts a workload.
        for _ in range(30):
            if self.api("GET", "/" + self.name, allow=(404,)):
                break
            time.sleep(2)
        priority = {0: "default", 1: "medium", 2: "high"}[payload["priority"]]
        print(f"🚀 Workload {self.name} in {workspace}, {env['IMAGE']} at {priority} priority")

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
        # A job that names SAFE_PENDING_MINUTES waits that long for a node to take its pod, not until its own limit.
        pending = os.environ.get("SAFE_PENDING_MINUTES", "")
        if pending and not pending.isdigit():
            raise ValueError(f"SAFE_PENDING_MINUTES must be a number of minutes, not {pending!r}")
        placed = time.time() + int(pending) * 60 if pending else None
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
            elif placed and time.time() > placed:
                raise NoGpu(f"no node took the pod in {pending} minutes: {status}")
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
    elif sys.argv[1] == "probe":
        Deployment().probe()
    else:
        deployment = Deployment()
        reports = Path(os.environ["RUNNER_TEMP"], "gpu-reports")
        try:
            deployment.create(Path(sys.argv[1]).read_text())
            sys.exit(deployment.collect(reports))
        except NoGpu as error:
            sys.exit(report_no_gpu(error, reports))
