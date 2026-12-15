# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Queue a GPU job of ci.yaml on the HTCondor pool from its trusted access point, read its state, cancel it.

    condor_job.py submit DIR SCRIPT
    condor_job.py status DIR    prints {"state": ..., "conclusion": ...}, a check run's two fields
    condor_job.py statuses DIR [DIR ...]
                                prints {DIR: {"state": ..., "conclusion": ..., "completion_time": ...}}
                                for each DIR that has a job
    condor_job.py cancel DIR

DIR is the job's own directory on the access point, one per job attempt. It keeps the submitted files,
the job's event log, output and error, and the reports the job returns, in DIR/gpu-reports. The job
carries DIR in AKLRSpool: submitting DIR again finds its job instead of queueing another.
A job not ended by the epoch second AKLR_DEADLINE, by default 24 hours to start plus its own limit, is
held, and so removed.
"""

import json
import os
import pwd
import re
import shutil
import subprocess
import sys
import time
from fcntl import LOCK_EX, flock
from pathlib import Path

PRIORITY = {"medium": 50, "high": 100}
# As long as GitHub Actions lets a job wait for a runner: the default time to start.
QUEUE_SECONDS = 24 * 3600
# Beyond the script's own limit: fetching the commit and creating its Python environment.
SETUP_SECONDS = 15 * 60
# Beyond the job's limit, what the worker's lease must still cover: the transfers and the drain.
LEASE_MARGIN_SECONDS = 15 * 60
# A job that started this many times, e.g. on lost workers, starts no more: it is held, and so ends.
MAX_STARTS = 3
# allowed_job_duration and allowed_execute_duration hold a job with these codes.
TIMEOUT_HOLD_CODES = {46, 47}
# periodic_hold holds a job with code 3 and this subcode when AKLR_DEADLINE passes.
DEADLINE_HOLD = (3, 1)
# condor_task.sh leaves this file in the reports when the script runs out of time. Before, it ended
# itself with SIGALRM.
TIMEOUT_MARKER = "aklr-timeout"
TIMEOUT_SIGNAL = 14
# Directories per query: a constraint well under Linux's 128 KiB limit on one argument.
QUERY_DIRECTORIES = 100
# The job ad attributes for the job's identity, from the submitting environment when it has them.
IDENTITY = {
    "GITHUB_RUN_ID": "AKLRRunId",
    "GITHUB_RUN_ATTEMPT": "AKLRRunAttempt",
    "AKLR_CHECK_ID": "AKLRCheckId",
}
RUNNING_STATES = {1: "queued", 2: "in_progress", 6: "in_progress", 7: "in_progress"}
ATTRIBUTES = (
    "ClusterId,ProcId,AKLRSpool,JobStatus,ExitBySignal,ExitCode,ExitSignal,CompletionDate,EnteredCurrentStatus,"
    "HoldReasonCode,HoldReasonSubCode,LastHoldReasonCode,LastHoldReasonSubCode"
)


def checked(name, value, pattern):
    # Every value written into the submit description passes here: none can quote, expand or add a line.
    if not re.fullmatch(pattern, value):
        sys.exit(f"{name} must match {pattern}, not {value!r}")
    return value


def constraint(directories):
    owner = checked("The owner", pwd.getpwuid(os.getuid()).pw_name, r"[A-Za-z0-9._-]+")
    spools = ", ".join(f'"{directory}"' for directory in directories)
    return f'identicalMember(AKLRSpool, {{{spools}}}) && Owner =?= "{owner}"'


def jobs(tool, directories, *options):
    query = [tool, "-json", "-constraint", constraint(directories), "-attributes", ATTRIBUTES, *options]
    output = subprocess.run(query, check=True, capture_output=True, text=True).stdout
    return json.loads(output) if output.strip() else []


def find(directories):
    """The job of each directory that has one, by its AKLRSpool: from the queue, else from the history."""
    found = {}
    for start in range(0, len(directories), QUERY_DIRECTORIES):
        batch = directories[start : start + QUERY_DIRECTORIES]
        for tool in ("condor_q", "condor_history"):
            missing = [directory for directory in batch if str(directory) not in found]
            if not missing:
                break
            # The history is read from its newest job back until every missing directory's job is found.
            options = ["-match", str(len(missing))] if tool == "condor_history" else []
            for job in jobs(tool, missing, *options):
                if job["AKLRSpool"] in found:
                    sys.exit(f"{job['AKLRSpool']} has more than one job")
                found[job["AKLRSpool"]] = job
    return found


def submit(directory, script):
    env = os.environ
    repository = checked("GITHUB_REPOSITORY", env["GITHUB_REPOSITORY"], r"[A-Za-z0-9-]+/[A-Za-z0-9_.-]+")
    commit = checked("GITHUB_SHA", env["GITHUB_SHA"], r"[0-9a-f]{40}")
    image = checked("IMAGE", env["IMAGE"], r"[A-Za-z0-9][A-Za-z0-9._/:-]*@sha256:[0-9a-f]{64}")
    minutes = int(checked("TIMEOUT_MINUTES", env["TIMEOUT_MINUTES"], r"[1-9][0-9]*"))
    priority = PRIORITY[checked("AKLR_GPU_PRIORITY", env["AKLR_GPU_PRIORITY"], "|".join(PRIORITY))]
    pool = checked("AKLR_CONDOR_POOL", env["AKLR_CONDOR_POOL"], r"[A-Za-z0-9._-]+")
    default_deadline = str(int(time.time()) + QUEUE_SECONDS + minutes * 60)
    deadline = checked("AKLR_DEADLINE", env.get("AKLR_DEADLINE", default_deadline), r"[1-9][0-9]*")
    names = [checked("PASS_ENV", name, r"[A-Za-z_][A-Za-z0-9_]*") for name in env.get("PASS_ENV", "").split()]
    execute_seconds = minutes * 60 + SETUP_SECONDS
    identity = [
        f"My.{attribute} = {checked(name, env[name], r'[1-9][0-9]*')}"
        for name, attribute in IDENTITY.items()
        if name in env
    ]
    if "GITHUB_JOB" in env:
        identity.append(f'My.AKLRJob = "{checked("GITHUB_JOB", env["GITHUB_JOB"], r"[A-Za-z0-9_-]+")}"')

    directory.mkdir(parents=True, exist_ok=True)
    lock = os.open(directory, os.O_RDONLY)
    flock(lock, LOCK_EX)
    if find([directory]):
        print(f"{directory} already has its job")
        return
    shutil.copy(Path(__file__).with_name("condor_task.sh"), directory / "condor_task.sh")
    shutil.copy(script, directory / "task.sh")
    # The values reach the job only through this file, never the submit description.
    passed = {name: env[name] for name in names if name in env}
    passed.update(
        TIMEOUT_MINUTES=str(minutes),
        AKLR_TIMEOUT_SECONDS=str(minutes * 60),
        AKLR_REPO=f"https://github.com/{repository}",
        AKLR_COMMIT=commit,
    )
    (directory / "task.env").write_text("".join(f"{name}={value}\0" for name, value in passed.items()))
    requirements = (
        f'TARGET.AKLRPool =?= "{pool}" && TARGET.AKLRImage =?= "{image}"'
        f" && TARGET.AKLRLeaseEnd >= time() + {execute_seconds + LEASE_MARGIN_SECONDS}"
        f" && time() < MY.AKLRDeadline && (MY.NumJobStarts ?: 0) < {MAX_STARTS}"
    )
    expired = "JobStatus != 3 && JobStatus != 4 && time() >= AKLRDeadline"
    description = [
        "universe = vanilla",
        f"executable = {directory}/condor_task.sh",
        f"initialdir = {directory}",
        f"transfer_input_files = {directory}/task.sh, {directory}/task.env",
        "should_transfer_files = YES",
        "when_to_transfer_output = ON_EXIT",
        "transfer_output_files = gpu-reports",
        f"log = {directory}/job.log",
        f"output = {directory}/job.out",
        f"error = {directory}/job.err",
        f"priority = {priority}",
        "request_gpus = 8",
        f"requirements = {requirements}",
        f"allowed_execute_duration = {execute_seconds}",
        f"periodic_hold = {expired} || (JobStatus == 1 && NumJobStarts >= {MAX_STARTS})",
        f'periodic_hold_reason = ifThenElse({expired}, "AKLR_DEADLINE passed", "Started {MAX_STARTS} times")',
        f"periodic_hold_subcode = ifThenElse({expired}, {DEADLINE_HOLD[1]}, 0)",
        "periodic_remove = JobStatus == 5",
        f'My.AKLRSpool = "{directory}"',
        f'My.AKLRPool = "{pool}"',
        f'My.AKLRImage = "{image}"',
        f"My.AKLRDeadline = {deadline}",
        *identity,
        "queue",
    ]
    (directory / "job.sub").write_text("\n".join(description) + "\n")
    subprocess.run(["condor_submit", str(directory / "job.sub")], cwd=directory, check=True)


def conclusion(job):
    status = job["JobStatus"]
    if status == 4 and job.get("ExitBySignal"):
        return "timed_out" if job.get("ExitSignal") == TIMEOUT_SIGNAL else "failure"
    if status == 4 and job.get("ExitCode") == 0:
        return "success"
    if status == 4:
        timed_out = Path(job["AKLRSpool"], "gpu-reports", TIMEOUT_MARKER).exists()
        return "timed_out" if timed_out else "failure"
    # A removed job keeps the code it was held with, if a policy removed it.
    prefix = "" if status == 5 else "Last"
    hold = (job.get(f"{prefix}HoldReasonCode"), job.get(f"{prefix}HoldReasonSubCode"))
    if status == 3 and hold[0] is None:
        return "cancelled"
    if status in (3, 5):
        timed_out = hold[0] in TIMEOUT_HOLD_CODES or hold == DEADLINE_HOLD
        return "timed_out" if timed_out else "failure"
    sys.exit(f"Unknown JobStatus {status}")


def state(job):
    if job["JobStatus"] in RUNNING_STATES:
        return {"state": RUNNING_STATES[job["JobStatus"]], "conclusion": None}
    return {"state": "completed", "conclusion": conclusion(job)}


def status(directory):
    found = find([directory])
    if not found:
        sys.exit(f"{directory} has no job")
    print(json.dumps(state(found[str(directory)])))


def statuses(directories):
    states = {}
    for spool, job in find(directories).items():
        states[spool] = {**state(job), "completion_time": None}
        if states[spool]["state"] == "completed":
            # HTCondor gives a removed job no CompletionDate.
            states[spool]["completion_time"] = job.get("CompletionDate") or job["EnteredCurrentStatus"]
    print(json.dumps(states))


def cancel(directory):
    # A removed job stays in the queue until its worker lets it go.
    if any(job["JobStatus"] != 3 for job in jobs("condor_q", [directory])):
        subprocess.run(["condor_rm", "-constraint", constraint([directory])], check=True)


def directory_argument(path):
    return Path(checked("DIR", str(Path(path).resolve()), r"/[A-Za-z0-9._/-]+"))


if __name__ == "__main__":
    command, path, *rest = sys.argv[1:]
    directory = directory_argument(path)
    if command == "submit":
        submit(directory, Path(*rest))
    elif command == "status":
        status(directory)
    elif command == "statuses":
        statuses([directory, *map(directory_argument, rest)])
    elif command == "cancel":
        cancel(directory)
    else:
        sys.exit(
            f"Unknown command {command}: use submit DIR SCRIPT, status DIR, statuses DIR... or cancel DIR"
        )
