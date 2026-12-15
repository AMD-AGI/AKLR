#!/usr/bin/env python3
"""GitHub check runs for AKLR GPU jobs queued on the HTCondor access point (AP).

  submit JOB SCRIPT  create JOB's queued check run, then queue SCRIPT through condor_job.py
  cancel RUN_ID      cancel every job of that workflow run, and conclude its check runs
  reconcile          update the check runs, stage the finished jobs' results under RUNNER_TEMP
  finish             after the upload of those results, conclude their check runs linked to ARTIFACT_URL

Each job keeps AKLR_CONDOR_SPOOL/<run>-<attempt>-<job>/check.json beside condor_job.py's directory job/.
Every command holds AKLR_CONDOR_SPOOL/.lock for its whole run.
"""

import argparse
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

JOBS = ("aiter-test", "sglang-test", "vllm-test")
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
    return path


def lock(directory):
    """Hold the AP's lock until this process exits."""
    handle = (directory / ".lock").open("a")
    fcntl.flock(handle, fcntl.LOCK_EX)
    return handle


def save(entry, record):
    temporary = entry / "check.json.tmp"
    temporary.write_text(json.dumps(record))
    temporary.replace(entry / "check.json")


def records(directory, repository):
    for path in sorted(directory.glob("*/check.json")):
        record = json.loads(path.read_text())
        if record["repository"] == repository:
            yield path.parent, record


def gh(*args):
    return json.loads(
        subprocess.run(["gh", "api", *args], check=True, stdout=subprocess.PIPE, text=True).stdout
    )


def field_arguments(fields):
    return [argument for name, value in fields.items() for argument in ("-f", f"{name}={value}")]


def condor_job(*args, extra_env=None):
    env = {name: os.environ[name] for name in CONDOR_ENV if name in os.environ}
    env.update(extra_env or {})
    command = [sys.executable, str(CONDOR_JOB), *args]
    return subprocess.run(command, env=env, check=True, stdout=subprocess.PIPE, text=True).stdout


def find_check(record):
    """The open check run of this job: an interrupted submit may have created it without saving its id."""
    path = f"repos/{record['repository']}/commits/{record['sha']}/check-runs"
    query = f"?check_name={quote(record['name'])}&filter=all&per_page=100"
    for page in gh("--paginate", "--slurp", path + query):
        for check in page["check_runs"]:
            if check["external_id"] == record["external_id"] and check["status"] != "completed":
                return check["id"]
    return None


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


def cancel(entry, record, conclusion, summary):
    """Remove the job from HTCondor, conclude its check run and forget it."""
    if (entry / "job").exists():
        condor_job("cancel", str(entry / "job"))
    conclude(record, conclusion, summary)
    shutil.rmtree(entry)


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
        or not run_id.isdigit()
        or not env["IMAGE"]
        or not re.fullmatch(r"[1-9][0-9]*", env["TIMEOUT_MINUTES"])
        or env["AKLR_GPU_PRIORITY"] not in ("medium", "high")
        or not all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) for name in passed)
        or any("TOKEN" in name or name.startswith("ACTIONS_") for name in passed)
    ):
        sys.exit("::error::Invalid job, script or environment for an HTCondor submission")
    directory = spool()
    handle = lock(directory)
    for other_entry, other in records(directory, repository):
        if other["run_id"] != run_id or other["job"] != job or other["attempt"] == attempt:
            continue
        if other["attempt"] > attempt:
            sys.exit(f"::error::Attempt {other['attempt']} of run {run_id} has already submitted {job}")
        cancel(other_entry, other, "cancelled", f"Replaced by attempt {attempt} of the workflow run.")

    entry = directory / f"{run_id}-{attempt}-{job}"
    if (entry / "check.json").exists():  # a retry of an interrupted submit
        record = json.loads((entry / "check.json").read_text())
    else:
        entry.mkdir(mode=0o700, exist_ok=True)
        record = dict(
            repository=repository,
            sha=sha,
            run_id=run_id,
            attempt=attempt,
            job=job,
            name=f"HTCondor / {job}",
            external_id=f"{repository}/{run_id}/{attempt}/{job}",
            deadline=time.time() + QUEUE_SECONDS + int(env["TIMEOUT_MINUTES"]) * 60,
            check_id=None,
            submitted=False,
            status="queued",
        )
        save(entry, record)
    if record["check_id"] is None:
        record["check_id"] = find_check(record)
    if record["check_id"] is None:
        fields = dict(name=record["name"], head_sha=sha, external_id=record["external_id"], status="queued")
        record["check_id"] = gh(f"repos/{repository}/check-runs", *field_arguments(fields))["id"]
    save(entry, record)

    # condor_job.py submit is idempotent: a retry after an interrupted submit queues no second job.
    if not record["submitted"]:
        submit_env = {name: env[name] for name in [*SUBMIT_ENV, *passed] if name in env}
        submit_env["GITHUB_JOB"] = job
        try:
            condor_job("submit", str(entry / "job"), script, extra_env=submit_env)
        except subprocess.CalledProcessError:
            # The failed submit may still have queued the job. If removing it fails, the record stays
            # and reconcile retries once the workflow run has ended.
            cancel(entry, record, "failure", "HTCondor did not accept the job.")
            sys.exit(f"::error::HTCondor did not accept {job}")
        record["submitted"] = True
        save(entry, record)
    handle.close()
    print(
        f"Queued {job} of run {run_id} attempt {attempt} on HTCondor at {env['AKLR_GPU_PRIORITY']} priority"
    )


def cancel_run(run_id):
    directory = spool()
    handle = lock(directory)
    for entry, record in records(directory, os.environ["GITHUB_REPOSITORY"]):
        if record["run_id"] == run_id:
            cancel(entry, record, "cancelled", "The workflow run cancelled the job.")
            print(f"Cancelled {record['job']} of run {run_id} attempt {record['attempt']}")
    handle.close()


def copy_file(source, target):
    """Copy a regular file without following a symbolic link or blocking on a pipe; skip anything else.
    Return whether it copied the file."""
    try:
        descriptor = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return False
    with os.fdopen(descriptor, "rb") as reader:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            return False
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as writer:
            shutil.copyfileobj(reader, writer)
    return True


def copy_reports(source, target):
    """Copy the files a worker returned; the names that actions/upload-artifact refuses stay behind.
    Return how many files it copied."""
    copied = 0
    if source.is_symlink() or not source.is_dir():
        return copied
    for root, directories, files in os.walk(source):
        directories[:] = [name for name in directories if not UNSAFE_NAME.search(name)]
        for name in files:
            if not UNSAFE_NAME.search(name):
                path = Path(root, name)
                copied += copy_file(path, target / path.relative_to(source))
    return copied


def reconcile_job(entry, record, results):
    """Bring one job's check run up to date; return its staged result once the job has ended."""
    repository, run_id, attempt = record["repository"], record["run_id"], record["attempt"]
    if time.time() > record["deadline"]:
        cancel(entry, record, "timed_out", "The job did not finish before its deadline.")
        return None
    run = gh(f"repos/{repository}/actions/runs/{run_id}/attempts/{attempt}")
    if run["conclusion"] == "cancelled":
        cancel(entry, record, "cancelled", "The workflow run was cancelled.")
        return None
    if not record["submitted"]:
        if run["status"] == "completed":
            cancel(entry, record, "failure", "The submission to HTCondor did not complete.")
        return None
    state = json.loads(condor_job("status", str(entry / "job")))
    if state["state"] != "completed":
        # A job HTCondor requeues after an eviction keeps its check run in progress.
        if state["state"] == "in_progress" and record["status"] != "in_progress":
            update_check(record, {"status": "in_progress"})
            record["status"] = "in_progress"
            save(entry, record)
        return None

    job = entry / "job"
    target = results / f"{run_id}-{attempt}" / record["job"]
    target.mkdir(parents=True)
    reports = copy_reports(job / "gpu-reports", target / "gpu-reports")
    for log in job.iterdir():
        if log.suffix in (".out", ".err", ".log") and not UNSAFE_NAME.search(log.name):
            copy_file(log, target / "logs" / log.name)
    conclusion, summary = state["conclusion"], f"HTCondor reported {state['conclusion']}."
    if conclusion == "success" and not reports:
        conclusion, summary = "failure", "The job succeeded but returned no gpu-reports."
    (target / "conclusion.txt").write_text(f"{conclusion}: {summary}\n")
    return dict(key=entry.name, check_id=record["check_id"], conclusion=conclusion, summary=summary)


def reconcile():
    results = Path(os.environ["RUNNER_TEMP"], "condor-results")
    shutil.rmtree(results, ignore_errors=True)
    directory = spool()
    handle = lock(directory)
    staged = []
    for entry, record in records(directory, os.environ["GITHUB_REPOSITORY"]):
        try:
            result = reconcile_job(entry, record, results)
        except (subprocess.CalledProcessError, OSError, ValueError, KeyError) as error:
            print(f"::warning::{entry.name}: {error!r}, retried at the next reconcile")
            continue
        if result:
            staged.append(result)
    handle.close()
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
    handle = lock(directory)
    for result in staged:
        entry = directory / result["key"]
        if not (entry / "check.json").exists():  # another finish concluded it
            continue
        record = json.loads((entry / "check.json").read_text())
        if record["check_id"] != result["check_id"]:
            continue
        conclude(record, result["conclusion"], f"{result['summary']} [Reports and logs]({artifact})")
        shutil.rmtree(entry)
        print(f"Concluded {record['job']} of run {record['run_id']}: {result['conclusion']}")
    handle.close()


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
