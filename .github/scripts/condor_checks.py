#!/usr/bin/env python3
"""GitHub check runs for AKLR GPU jobs queued on the HTCondor access point (AP).

  submit JOB SCRIPT  create JOB's queued check run, then queue SCRIPT through condor_job.py
  cancel RUN_ID      remove every job of that workflow run from HTCondor
  reconcile          update the check runs, stage the ended jobs' results under RUNNER_TEMP
  finish             after the upload of those results, conclude their check runs linked to ARTIFACT_URL

Each job keeps AKLR_CONDOR_SPOOL/<run>-<attempt>-<job>/check.json beside condor_job.py's directory job/.
HTCondor decides how a job ends: submit and cancel only queue and remove jobs, and reconcile and finish
conclude check runs from what HTCondor reports. Each holds the lock of a workflow run while it changes
that run's jobs, the byte at offset run ID of AKLR_CONDOR_SPOOL/.lock, so no run waits for another.
"""

import argparse
import contextlib
import fcntl
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote

# The validation reports gpu_tests.sh returns, beside its JUnit XML and coverage data: condor-ci.yaml
# validates every job, and aiter-test's against the baseline AITER.
VALIDATIONS = {
    "aiter-test": ("validation-report",),
    "sglang-test": ("validation-report", "validation-check"),
    "vllm-test": ("validation-report", "validation-check"),
}
JOBS = tuple(VALIDATIONS)
CONDOR_JOB = Path(__file__).with_name("condor_job.py")
# As long as GitHub Actions lets a job wait for a runner.
QUEUE_SECONDS = 24 * 3600
# What condor_job.py sees of this environment: never GH_TOKEN or the runner's ACTIONS_* tokens.
CONDOR_ENV = ("PATH", "HOME", "LANG", "CONDOR_CONFIG", "AKLR_CONDOR_POOL", "AKLR_CONDOR_SPOOL")
SUBMIT_ENV = (
    "GITHUB_REPOSITORY",
    "GITHUB_SHA",
    "GITHUB_RUN_ID",
    "GITHUB_RUN_ATTEMPT",
    "IMAGE",
    "TIMEOUT_MINUTES",
    "AKLR_GPU_PRIORITY",
    "PASS_ENV",
)
# Characters actions/upload-artifact refuses in a path.
UNSAFE_NAME = re.compile(r'[":<>|*?\r\n]')


def spool():
    path = Path(os.environ["AKLR_CONDOR_SPOOL"])
    if not path.is_absolute():
        sys.exit("::error::AKLR_CONDOR_SPOOL must be an absolute path")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    # condor_job.py names a job by its resolved directory.
    return path.resolve()


@contextlib.contextmanager
def run_lock(directory, run_id):
    """Hold the lock of one workflow run's jobs. A process holds one at a time: closing releases them all."""
    if not re.fullmatch(r"[0-9]+", run_id) or int(run_id) >= 2**63:
        sys.exit(f"::error::Invalid workflow run ID {run_id}")
    with (directory / ".lock").open("a") as handle:
        fcntl.lockf(handle, fcntl.LOCK_EX, 1, int(run_id))
        yield


def load(entry):
    """The job's record, or None once finish or reconcile has removed it."""
    path = entry / "check.json"
    return json.loads(path.read_text()) if path.exists() else None


def save(entry, record):
    temporary = entry / "check.json.tmp"
    temporary.write_text(json.dumps(record))
    temporary.replace(entry / "check.json")


def records(directory, repository):
    for path in sorted(directory.glob("*/check.json")):
        try:
            record = json.loads(path.read_text())
        except FileNotFoundError:  # reconcile or finish removed it meanwhile
            continue
        if record["repository"] == repository:
            yield path.parent, record


def check_fields(record):
    external_id = f"{record['repository']}/{record['run_id']}/{record['attempt']}/{record['job']}"
    return {"name": f"HTCondor / {record['job']}", "external_id": external_id}


def gh(*args):
    return subprocess.run(["gh", "api", *args], check=True, stdout=subprocess.PIPE, text=True).stdout


def field_arguments(fields):
    return [argument for name, value in fields.items() for argument in ("-f", f"{name}={value}")]


def condor_job(*args, extra_env=None):
    env = {name: os.environ[name] for name in CONDOR_ENV if name in os.environ}
    env.update(extra_env or {})
    command = [sys.executable, str(CONDOR_JOB), *args]
    return subprocess.run(command, env=env, check=True, stdout=subprocess.PIPE, text=True).stdout


def find_check(record):
    """The open check run of this job: an interrupted submit may have created it without saving its id."""
    fields = check_fields(record)
    path = f"repos/{record['repository']}/commits/{record['sha']}/check-runs"
    query = f"?check_name={quote(fields['name'])}&filter=all&per_page=100"
    # gh applies --jq to each page; the gh of Ubuntu 24.04 has no --slurp.
    match = f'.check_runs[] | select(.external_id == {json.dumps(fields["external_id"])} and .status != "completed")'
    ids = gh("--paginate", path + query, "--jq", f"{match} | .id").split()
    return int(ids[0]) if ids else None


def update_check(record, fields):
    path = f"repos/{record['repository']}/check-runs/{record['check_id']}"
    gh("--method", "PATCH", path, *field_arguments(fields))


def conclude(record, conclusion, summary):
    record["check_id"] = record["check_id"] or find_check(record)
    if record["check_id"] is None:
        return
    fields = {
        "status": "completed",
        "conclusion": conclusion,
        "output[title]": f"{record['job']}: {conclusion}",
        "output[summary]": summary,
    }
    update_check(record, fields)


def submit(job, script):
    env = os.environ
    repository, sha, run_id = env["GITHUB_REPOSITORY"], env["GITHUB_SHA"], env["GITHUB_RUN_ID"]
    attempt = int(env["GITHUB_RUN_ATTEMPT"])
    passed = env.get("PASS_ENV", "").split()
    if (
        job not in JOBS
        or not Path(script).is_file()
        or not re.fullmatch(r"[\w.-]+/[\w.-]+", repository)
        or not re.fullmatch(r"[0-9a-f]{40}", sha)
        or not env["IMAGE"]
        or not re.fullmatch(r"[1-9][0-9]*", env["TIMEOUT_MINUTES"])
        or env["AKLR_GPU_PRIORITY"] not in ("medium", "high")
        or not all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) for name in passed)
        or any("TOKEN" in name or name.startswith("ACTIONS_") for name in passed)
    ):
        sys.exit("::error::Invalid job, script or environment for an HTCondor submission")
    directory = spool()
    with run_lock(directory, run_id):
        for other_entry, other in records(directory, repository):
            if other["run_id"] != run_id or other["job"] != job or other["attempt"] == attempt:
                continue
            if other["attempt"] > attempt:
                sys.exit(f"::error::Attempt {other['attempt']} of run {run_id} has already submitted {job}")
            # Only the latest attempt's job runs. Reconcile concludes the older check from HTCondor's report.
            condor_job("cancel", str(other_entry / "job"))

        entry = directory / f"{run_id}-{attempt}-{job}"
        entry.mkdir(mode=0o700, exist_ok=True)
        record = load(entry)
        if record is None:  # not a retry of an interrupted or rejected submit
            record = dict(
                repository=repository,
                sha=sha,
                run_id=run_id,
                attempt=attempt,
                job=job,
                deadline=int(time.time()) + QUEUE_SECONDS + int(env["TIMEOUT_MINUTES"]) * 60,
                check_id=None,
                status="queued",
            )
            save(entry, record)
        if record["check_id"] is None:
            record["check_id"] = find_check(record)
        if record["check_id"] is None:
            fields = dict(check_fields(record), head_sha=sha, status="queued")
            created = gh(f"repos/{repository}/check-runs", *field_arguments(fields))
            record["check_id"] = json.loads(created)["id"]
        save(entry, record)

        # condor_job.py submit is idempotent: a retry queues no second job. HTCondor ends it at its deadline.
        submit_env = {name: env[name] for name in [*SUBMIT_ENV, *passed] if name in env}
        submit_env.update(
            GITHUB_JOB=job, AKLR_DEADLINE=str(int(record["deadline"])), AKLR_CHECK_ID=str(record["check_id"])
        )
        try:
            condor_job("submit", str(entry / "job"), script, extra_env=submit_env)
        except subprocess.CalledProcessError:
            # It may still have queued the job. Reconcile fails the check if there is none once the run ends.
            sys.exit(f"::error::HTCondor did not accept {job}")
    print(
        f"Queued {job} of run {run_id} attempt {attempt} on HTCondor at {env['AKLR_GPU_PRIORITY']} priority"
    )


def cancel_run(run_id):
    directory = spool()
    with run_lock(directory, run_id):
        for entry, record in records(directory, os.environ["GITHUB_REPOSITORY"]):
            if record["run_id"] == run_id:
                condor_job("cancel", str(entry / "job"))
                print(f"Removed {record['job']} of run {run_id} attempt {record['attempt']} from HTCondor")
    print("The next reconcile concludes their checks")


def copy_file(source, target):
    """Copy a regular file without following a symbolic link or blocking on a pipe; skip anything else."""
    try:
        descriptor = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return
    with os.fdopen(descriptor, "rb") as reader:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as writer:
            shutil.copyfileobj(reader, writer)


def copy_reports(source, target):
    """Copy the files a worker returned; the names that actions/upload-artifact refuses stay behind."""
    if source.is_symlink() or not source.is_dir():
        return
    for root, directories, files in os.walk(source):
        directories[:] = [name for name in directories if not UNSAFE_NAME.search(name)]
        for name in files:
            if not UNSAFE_NAME.search(name):
                path = Path(root, name)
                copy_file(path, target / path.relative_to(source))


def run_attempt(record):
    """The workflow run attempt that submitted the job, or None if GitHub does not return it."""
    path = f"repos/{record['repository']}/actions/runs/{record['run_id']}/attempts/{record['attempt']}"
    try:
        return json.loads(gh(path))
    except subprocess.CalledProcessError as error:
        print(f"::warning::{path}: {error!r}, retried at the next reconcile")
        return None


def reconcile_job(entry, record, run, state, results):
    """Bring one job's check run up to date; return its staged result once HTCondor reports the job ended."""
    job = entry / "job"
    if state is None:  # never queued, or gone from HTCondor's history
        if run is not None and run["status"] == "completed":
            conclusion = "cancelled" if run["conclusion"] == "cancelled" else "failure"
            conclude(record, conclusion, "HTCondor has no job for this check run.")
            shutil.rmtree(entry)
        return None
    if state["state"] != "completed":
        if time.time() > record["deadline"] or (run is not None and run["conclusion"] == "cancelled"):
            # A later reconcile reports how the job ended, which may be before its removal.
            condor_job("cancel", str(job))
        elif state["state"] == "in_progress" and record["status"] != "in_progress":
            # A job HTCondor requeues after an eviction keeps its check run in progress.
            update_check(record, {"status": "in_progress"})
            record["status"] = "in_progress"
            save(entry, record)
        return None

    target = results / f"{record['run_id']}-{record['attempt']}" / record["job"]
    target.mkdir(parents=True)
    copy_reports(job / "gpu-reports", target / "gpu-reports")
    for log in job.iterdir():
        if log.suffix in (".out", ".err", ".log") and not UNSAFE_NAME.search(log.name):
            copy_file(log, target / "logs" / log.name)
    reported = state["conclusion"]
    conclusion, summary = reported, f"HTCondor reported {reported}."
    ended = state["completion_time"]
    if reported != "success" and ended is not None and ended > record["deadline"]:
        conclusion, summary = "timed_out", f"HTCondor reported {reported} after the job's deadline."
    reports = target / "gpu-reports"
    required = ["test-reports/aklr.xml", f"coverage_data_{record['job']}"]
    for name in VALIDATIONS[record["job"]]:
        required += [f"{name}/report.json", f"{name}/report.md"]
    missing = [
        name for name in required if not (reports / name).is_file() or (reports / name).stat().st_size == 0
    ]
    if conclusion == "success" and missing:
        conclusion, summary = "failure", f"The job succeeded without a non-empty {', '.join(missing)}."
    (target / "conclusion.txt").write_text(f"{conclusion}: {summary}\n")
    staged = dict(key=entry.name, run_id=record["run_id"], check_id=record["check_id"])
    return dict(staged, conclusion=conclusion, summary=summary)


def reconcile():
    results = Path(os.environ["RUNNER_TEMP"], "condor-results")
    shutil.rmtree(results, ignore_errors=True)
    directory = spool()
    entries = dict(records(directory, os.environ["GITHUB_REPOSITORY"]))
    # Read before HTCondor: a job missing from HTCondor then was not queued by a submit that has ended.
    runs = {}
    for record in entries.values():
        if (record["run_id"], record["attempt"]) not in runs:
            runs[record["run_id"], record["attempt"]] = run_attempt(record)
    jobs = [str(entry / "job") for entry in entries]
    states = json.loads(condor_job("statuses", *jobs)) if jobs else {}
    staged = []
    for entry, snapshot in entries.items():
        run, state = runs[snapshot["run_id"], snapshot["attempt"]], states.get(str(entry / "job"))
        try:
            # Read again: a submit saves its check run's id before HTCondor can report the job.
            with run_lock(directory, snapshot["run_id"]):
                record = load(entry)
                if record is None:  # an earlier finish concluded it
                    continue
                result = reconcile_job(entry, record, run, state, results)
        except (subprocess.CalledProcessError, OSError, ValueError, KeyError) as error:
            print(f"::warning::{entry.name}: {error!r}, retried at the next reconcile")
            continue
        if result:
            staged.append(result)
    Path(os.environ["RUNNER_TEMP"], "condor-staged.json").write_text(json.dumps(staged))
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        output.write(f"ready={'true' if staged else 'false'}\n")
    print(f"Staged the results of {len(staged)} HTCondor jobs")


def finish():
    artifact = os.environ["ARTIFACT_URL"]
    if not artifact.startswith("https://"):
        sys.exit("::error::ARTIFACT_URL must be an https URL")
    staged = json.loads(Path(os.environ["RUNNER_TEMP"], "condor-staged.json").read_text())
    directory = spool()
    for result in staged:
        entry = directory / result["key"]
        with run_lock(directory, result["run_id"]):
            record = load(entry)
            # Gone or replaced: an earlier finish concluded it.
            if record is None or record["check_id"] != result["check_id"]:
                continue
            conclude(record, result["conclusion"], f"{result['summary']} [Reports and logs]({artifact})")
            shutil.rmtree(entry)
        print(f"Concluded {record['job']} of run {record['run_id']}: {result['conclusion']}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    submit_parser = commands.add_parser("submit")
    submit_parser.add_argument("job", choices=JOBS)
    submit_parser.add_argument("script")
    cancel_parser = commands.add_parser("cancel")
    cancel_parser.add_argument("run_id", type=int)
    commands.add_parser("reconcile")
    commands.add_parser("finish")
    args = parser.parse_args()
    if args.command == "submit":
        submit(args.job, args.script)
    elif args.command == "cancel":
        cancel_run(str(args.run_id))
    elif args.command == "reconcile":
        reconcile()
    else:
        finish()


if __name__ == "__main__":
    main()
