"""Prepare a Worker run in its plan job: the version it starts from, the image, and what earlier runs of its request left.

Everything the later jobs need goes to prepared/, so that they need no credentials.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.github import Repository, set_output
from common.progress.snapshots import download_results
from common.scenario import PLAN_FILE
from common.worker_run import worker_runs
from scenarios.inference.simulation import create_candidates
from scenarios.inference.version import (
    CANDIDATES,
    MEASURED,
    PLUGINS,
    PREPARED,
    VERSION,
    Candidate,
    run_git,
    with_measurements,
)
from scenarios.inference.workload_cli import group_directory
from scenarios.inference.workload_target import E2E_TARGET_ID

HF_CACHE = "/mnt/hf_cache"
# The artifacts of a kernel run, by the directory that Candidate.file reads.
KERNEL_ARTIFACTS = {"kernels": "kernels", "measured": "measured-schemas"}


def request_runs(issue):
    """The runs of the issue's request. A trial without an issue has none."""
    if not issue:
        return []
    return worker_runs(Repository(os.environ["GITHUB_REPOSITORY"]), int(issue))


def check_out_version(branch, is_required=False):
    """Check out the branch's version, or main when the request has none yet. Returns its commit."""
    command = ["git", "rev-parse", "--quiet", "--verify", f"origin/{branch}"]
    commit = subprocess.run(command, capture_output=True, text=True).stdout.strip()
    if is_required and not commit:
        sys.exit(f"There is no branch {branch}")
    commit = commit or os.environ["GITHUB_SHA"]
    subprocess.run(["git", "worktree", "add", "--quiet", "--detach", VERSION, commit], check=True)
    return commit


def read_rounds(runs):
    """The records of the request's rounds. A round counts once its version was committed."""
    return [read_artifact(run, "round", "round.json") for run in runs if run.find_artifact("round")]


def read_artifact(run, name, file):
    directory = PREPARED / "artifacts" / str(run.id)
    run.repository.download_artifact(run.find_artifact(name), directory)
    return json.loads((directory / file).read_text())


def read_e2e_result(run):
    """The result of the run's end-to-end step, or None."""
    if E2E_TARGET_ID not in run.target_ids:
        return None
    directory = PREPARED / "results" / str(run.id)
    download_results(run.repository, run.id, directory)
    file = directory / f"{E2E_TARGET_ID}.json"
    return json.loads(file.read_text()) if file.is_file() else None


def read_acceptance(runs):
    """What the final acceptance measured, when one has ended since the last round."""
    for run in reversed(runs):
        if run.find_artifact("round"):
            return None
        result = read_e2e_result(run)
        # A failed step has no accuracy. The gain of a delivery is over another baseline.
        if result and "accuracy" in result["details"] and result["details"].get("mode") != "delivery":
            return result["details"]
    return None


def check_load(target, rounds):
    """Exit when the step has another load than the baseline: the gains of the rounds could not be multiplied."""
    for name in ("workload", "concurrency"):
        measured = rounds[0].get(name, target[name]) if rounds else target[name]
        if measured != target[name]:
            sys.exit(
                f"The request's baseline has {name} {measured}, not {target[name]}: another load is another issue"
            )


def check_removed(paths, commit, rounds):
    """Exit when the request changed nothing at one of the paths since its baseline."""
    for path in paths:
        original = rounds[0]["commit"] if rounds else commit
        if not run_git(
            "--literal-pathspecs", "diff", "--name-only", original, commit, "--", *with_measurements([path])
        ):
            sys.exit(f"{path} did not change since the baseline, so there is nothing to take back")


def prepare_delivery(branch, commit, runs):
    """What a delivery is measured with, or `accepted`: the run that accepted its code already, with the details."""
    base = run_git("merge-base", "origin/main", commit).strip()
    changed = run_git("diff", "--name-only", "--no-renames", base, commit).splitlines()
    others = [path for path in changed if not path.startswith(PLUGINS)]
    if others or not changed:
        sys.exit(f"A delivery changes files of {' and '.join(PLUGINS)} only, not {others}")
    accepted = find_accepted(runs, commit)
    if accepted and base != run_git("rev-parse", "origin/main").strip():
        sys.exit("The delivery is not based on the newest main: merge main into it")
    measured_from = run_git("rev-parse", f"origin/{branch}").strip()
    return {"baseline": base, "measured_from": measured_from, "accepted": accepted}


def find_accepted(runs, commit):
    """The newest final acceptance that passed for the code of the commit, or None."""
    for run in reversed(runs):
        result = read_e2e_result(run)
        if result and result["outcome"] == "success" and result["details"].get("mode") == "acceptance":
            paths = ["--", ".", f":(exclude){MEASURED.parts[0]}"]
            version = result["details"]["version"]
            if not run_git("diff", "--name-only", version, commit, *paths):
                return {"run": run.id, "details": result["details"]}
    return None


def collect_candidates(runs, rounds):
    """Every kernel that a run delivered and no round has decided on, with its files saved in CANDIDATES."""
    decided = [candidate for record in rounds for candidate in record["candidates"]]
    collected = []
    for run in runs:
        if not run.is_finished or not run.find_artifact("measured-schemas"):
            continue
        for kind, name in KERNEL_ARTIFACTS.items():
            if artifact := run.find_artifact(name):
                run.repository.download_artifact(artifact, CANDIDATES / str(run.id) / kind)
        measured = CANDIDATES / str(run.id) / "measured"
        paths = sorted(str(file.relative_to(measured)) for file in measured.rglob("*.json"))
        collected += [
            Candidate(run.id, path) for path in paths if {"run": run.id, "path": path} not in decided
        ]
    return collected


def find_beaten(schemas, others):
    """The candidates that dispatch would never choose: at every Point another kernel is at least as fast.

    `schemas` has the measured schema of each candidate, the oldest first, and `others` those of the version.
    """
    best = {}
    for owner, schema in [*((None, other) for other in others), *schemas.items()]:
        for point, speedup in read_speedups(schema).items():
            if speedup >= best.get(point, (0, None))[0]:
                best[point] = (speedup, owner)
    winners = [owner for _, owner in best.values()]
    return [candidate for candidate in schemas if candidate not in winners]


def read_speedups(schema):
    return {
        (
            schema["contract_id"],
            json.dumps([workload["axes"], workload.get("scalars")], sort_keys=True),
        ): workload["speedup"]
        for workload in schema["workloads"]
        if workload.get("speedup")
    }


def read_version_schemas(contracts, removed):
    """The schemas of the version for the contracts, measured where it has measurements, but for the removed paths."""
    files = {path.relative_to(VERSION): path for path in VERSION.glob("aklr/plugins/**/impls/**/*.json")}
    measured = VERSION / MEASURED
    files |= {path.relative_to(measured): path for path in measured.rglob("*.json")}
    left = (file for path, file in files.items() if not any(map(path.is_relative_to, removed)))
    schemas = (json.loads(file.read_text()) for file in left)
    return [schema for schema in schemas if schema.get("contract_id") in contracts]


def is_measured_kernel(candidate):
    """Whether the version has the kernel that was measured. The branch starts later than the measurement."""
    file = VERSION / candidate.path
    measured = json.loads(candidate.file("measured").read_text())
    return file.is_file() and json.loads(file.read_text())["kernel"] == measured["kernel"]


def prepare_round(target, runs, rounds):
    """The kernels of the next round, and those to skip."""
    if target.get("simulate") is not None:
        return create_candidates(target, int(os.environ["GITHUB_RUN_ID"])), []
    collected = collect_candidates(runs, rounds)
    if not rounds:
        # Only the measurements that the committed kernels lack belong to the baseline.
        committed = [candidate for candidate in collected if not candidate.file("kernels").is_file()]
        measured = [candidate for candidate in committed if is_measured_kernel(candidate)]
        return measured, [candidate for candidate in committed if candidate not in measured]
    collected = [candidate for candidate in collected if candidate.file("kernels").is_file()]
    schemas = {candidate: json.loads(candidate.file("measured").read_text()) for candidate in collected}
    contracts = {schema["contract_id"] for schema in schemas.values()}
    beaten = find_beaten(schemas, read_version_schemas(contracts, target.get("remove", ())))
    return [candidate for candidate in collected if candidate not in beaten], beaten


def prepare_benchmark(package, workload, commit):
    """Plan a benchmark of the version for the workload's model. Returns the plan of the group."""
    model, _, framework, _ = workload.split("/")
    directory = (PREPARED / package).resolve()
    options = ["--models", model, "--frameworks", framework, "--commit", commit, "--force"]
    for command in (
        ["plan", *options, "--gpu-runner", "aklr-safe", "--out", directory],
        ["inspect-images", "--plan", directory],
    ):
        subprocess.run([sys.executable, "-m", package, *command], cwd=VERSION / "benchmarks", check=True)
    return json.loads((directory / group_directory(workload) / "plan.json").read_text())


def main():
    plan = json.loads(PLAN_FILE.read_text())
    target = plan["targets"][0]
    PREPARED.mkdir()
    is_delivery = target.get("mode") == "delivery"
    work_branch = os.environ["WORK_BRANCH"]
    branch = f"shepherd/deliver-{plan.get('issue')}" if is_delivery else work_branch
    commit = check_out_version(branch, is_required=is_delivery)
    runs = request_runs(plan.get("issue"))
    rounds = read_rounds(runs)
    if target["id"] == E2E_TARGET_ID:
        check_load(target, rounds)
        check_removed(target["remove"], commit, rounds)
    for arm in target.get("arms", ()):
        check_removed(arm.get("remove", ()), commit, rounds)
    acceptance = read_acceptance(runs)
    measured = acceptance or (rounds[-1] if rounds else {"total_gain": 0.0})
    state = {
        "round": len(rounds) + 1,
        "version": commit,
        "rounds": rounds,
        "acceptance": acceptance,
        "total_gain": measured["total_gain"],
        "candidates": [],
        "skipped": [],
    }
    if target.get("mode") == "round":
        candidates, skipped = prepare_round(target, runs, rounds)
        state["candidates"], state["skipped"] = (
            [vars(kernel) for kernel in kernels] for kernels in (candidates, skipped)
        )
    if is_delivery:
        state |= prepare_delivery(work_branch, commit, runs)
    (PREPARED / "state.json").write_text(json.dumps(state, indent=2))
    set_output("version", commit)
    if target.get("simulate") is not None or state.get("accepted"):
        set_output("runner", "ubuntu-latest")
        # An empty container runs the job on the machine itself.
        set_output("container", "")
        return
    plan = prepare_benchmark("e2e_perf", target["workload"], commit)
    group = PREPARED / "e2e_perf" / group_directory(target["workload"])
    shutil.copy(group / "execution.json", PREPARED)
    environment = {"FRAMEWORK": plan["framework"]["id"], "AITER": plan["recipe"].get("aiter", "image")}
    (PREPARED / "install.env").write_text("".join(f"{name}={value}\n" for name, value in environment.items()))
    if target.get("mode") in ("acceptance", "delivery"):
        prepare_benchmark("accuracy", target["workload"], commit)
    set_output("runner", os.environ["INFERENCE_RUNNER"])
    # The runner's dedicated workspace is where the CI of AKLR queues.
    container = {"image": plan["image"]["run"], "env": {"AKLR_GPU_WORKSPACE": "dev"}}
    set_output("container", {**container, "volumes": [f"{HF_CACHE}:{HF_CACHE}:ro"]})


if __name__ == "__main__":
    main()
