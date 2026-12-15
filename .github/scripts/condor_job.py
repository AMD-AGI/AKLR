# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Queue a GPU job of ci.yaml on the HTCondor pool from its trusted access point, read its state, cancel it.

    condor_job.py submit DIR SCRIPT
    condor_job.py status DIR    prints {"state": ..., "conclusion": ...}, a check run's two fields
    condor_job.py cancel DIR

DIR is the job's own directory on the access point, one per job attempt. It keeps the submitted files,
the job's event log, output and error, and the reports the job returns, in DIR/gpu-reports. The job
carries DIR in AKLRSpool: submitting DIR again finds its job instead of queueing another.
"""

import json
import os
import pwd
import re
import shutil
import subprocess
import sys
from fcntl import LOCK_EX, flock
from pathlib import Path

PRIORITY = {"medium": 50, "high": 100}
# Beyond the script's own limit: fetching the commit and creating its Python environment.
SETUP_SECONDS = 15 * 60
# Beyond the job's limit, what the worker's lease must still cover: the transfers and the drain.
LEASE_MARGIN_SECONDS = 15 * 60
# A job evicted this many times, e.g. by lost workers, is held, and so ends.
MAX_STARTS = 3
# allowed_job_duration and allowed_execute_duration hold a job with these codes.
TIMEOUT_HOLD_CODES = {46, 47}
# condor_task.sh ends itself with SIGALRM when the script runs out of time.
TIMEOUT_SIGNAL = 14
RUNNING_STATES = {1: "queued", 2: "in_progress", 6: "in_progress", 7: "in_progress"}
ATTRIBUTES = "ClusterId,ProcId,JobStatus,ExitBySignal,ExitCode,ExitSignal,HoldReasonCode,LastHoldReasonCode"


def checked(name, value, pattern):
    # Every value written into the submit description passes here: none can quote, expand or add a line.
    if not re.fullmatch(pattern, value):
        sys.exit(f"{name} must match {pattern}, not {value!r}")
    return value


def constraint(directory):
    owner = checked("The owner", pwd.getpwuid(os.getuid()).pw_name, r"[A-Za-z0-9._-]+")
    return f'AKLRSpool =?= "{directory}" && Owner =?= "{owner}"'


def jobs(tool, directory, *options):
    query = [tool, "-json", "-constraint", constraint(directory), "-attributes", ATTRIBUTES, *options]
    output = subprocess.run(query, check=True, capture_output=True, text=True).stdout
    return json.loads(output) if output.strip() else []


def find(directory):
    return jobs("condor_q", directory) or jobs("condor_history", directory, "-match", "1")


def submit(directory, script):
    env = os.environ
    repository = checked("GITHUB_REPOSITORY", env["GITHUB_REPOSITORY"], r"[A-Za-z0-9-]+/[A-Za-z0-9_.-]+")
    commit = checked("GITHUB_SHA", env["GITHUB_SHA"], r"[0-9a-f]{40}")
    image = checked("IMAGE", env["IMAGE"], r"[A-Za-z0-9][A-Za-z0-9._/:-]*@sha256:[0-9a-f]{64}")
    minutes = int(checked("TIMEOUT_MINUTES", env["TIMEOUT_MINUTES"], r"[1-9][0-9]*"))
    priority = PRIORITY[checked("AKLR_GPU_PRIORITY", env["AKLR_GPU_PRIORITY"], "|".join(PRIORITY))]
    pool = checked("AKLR_CONDOR_POOL", env["AKLR_CONDOR_POOL"], r"[A-Za-z0-9._-]+")
    names = [checked("PASS_ENV", name, r"[A-Za-z_][A-Za-z0-9_]*") for name in env.get("PASS_ENV", "").split()]
    execute_seconds = minutes * 60 + SETUP_SECONDS

    directory.mkdir(parents=True, exist_ok=True)
    lock = os.open(directory, os.O_RDONLY)
    flock(lock, LOCK_EX)
    if find(directory):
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
        f'TARGET.AKLRPool =?= "{pool}" && TARGET.AKLRImage =?= "{image}" && TARGET.Mi355x >= 8'
        f" && TARGET.AKLRLeaseEnd >= time() + {execute_seconds + LEASE_MARGIN_SECONDS}"
    )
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
        "request_Mi355x = 8",
        f"requirements = {requirements}",
        f"allowed_execute_duration = {execute_seconds}",
        f"periodic_hold = JobStatus == 1 && NumJobStarts >= {MAX_STARTS}",
        "periodic_remove = JobStatus == 5",
        f'My.AKLRSpool = "{directory}"',
        f'My.AKLRPool = "{pool}"',
        f'My.AKLRImage = "{image}"',
        "queue",
    ]
    (directory / "job.sub").write_text("\n".join(description) + "\n")
    subprocess.run(["condor_submit", str(directory / "job.sub")], cwd=directory, check=True)


def conclusion(job):
    status = job["JobStatus"]
    if status == 4 and job.get("ExitBySignal"):
        return "timed_out" if job.get("ExitSignal") == TIMEOUT_SIGNAL else "failure"
    if status == 4:
        return "success" if job.get("ExitCode") == 0 else "failure"
    # A removed job keeps the code it was held with, if a policy removed it.
    hold_code = job.get("HoldReasonCode" if status == 5 else "LastHoldReasonCode")
    if status == 3 and hold_code is None:
        return "cancelled"
    if status in (3, 5):
        return "timed_out" if hold_code in TIMEOUT_HOLD_CODES else "failure"
    sys.exit(f"Unknown JobStatus {status}")


def status(directory):
    found = find(directory)
    if len(found) != 1:
        sys.exit(f"{directory} has {len(found)} jobs, not one")
    [job] = found
    if job["JobStatus"] in RUNNING_STATES:
        print(json.dumps({"state": RUNNING_STATES[job["JobStatus"]], "conclusion": None}))
    else:
        print(json.dumps({"state": "completed", "conclusion": conclusion(job)}))


def cancel(directory):
    # A removed job stays in the queue until its worker lets it go.
    if any(job["JobStatus"] != 3 for job in jobs("condor_q", directory)):
        subprocess.run(["condor_rm", "-constraint", constraint(directory)], check=True)


if __name__ == "__main__":
    command, path, *rest = sys.argv[1:]
    directory = Path(checked("DIR", str(Path(path).resolve()), r"/[A-Za-z0-9._/-]+"))
    if command == "submit":
        submit(directory, Path(*rest))
    elif command == "status":
        status(directory)
    elif command == "cancel":
        cancel(directory)
    else:
        sys.exit(f"Unknown command {command}: use submit DIR SCRIPT, status DIR or cancel DIR")
