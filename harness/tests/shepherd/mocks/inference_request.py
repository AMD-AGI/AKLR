"""An inference request in a real git repository, and what the jobs of its runs do."""

import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SHEPHERD = ROOT / "harness/automations/shepherd"
from scenarios.inference.workers import prepare
from scenarios.inference.workers.inference.worker import InferenceWorker

BRANCH = "shepherd/inference-7"
KERNEL = "aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a/{}.json"
TARGET = {
    "id": "e2e",
    "workload": "model/mi355x/sglang/8k1k",
    "concurrency": 48,
    "goal": 0.10,
}


def git(directory, *arguments):
    done = subprocess.run(["git", "-C", directory, *arguments], check=True, capture_output=True, text=True)
    return done.stdout.strip()


def schema(speedup=None, m=1, contract="gemm@1.0"):
    measured = {} if speedup is None else {"accuracy": "passed", "speedup": speedup}
    return json.dumps(
        {"contract_id": contract, "kernel": {"sources": [m]}, "workloads": [{"axes": {"m": m}, **measured}]}
    )


class Run:
    is_finished = True

    def __init__(self, id, artifacts, target="kernel"):
        self.id, self.artifacts, self.repository = id, artifacts, self
        self.target_ids = {target}

    def find_artifact(self, name):
        return self.artifacts.get(name)

    def download_artifact(self, artifact, directory):
        for path, text in artifact.items():
            file = Path(directory, path)
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text)


class Request:
    """The request's repository, its runs, and what the jobs of the next run do."""

    def __init__(self, directory, monkeypatch):
        self.directory, self.monkeypatch, self.runs = directory, monkeypatch, []
        self.origin = directory / "origin"
        self.origin.mkdir()
        git(self.origin, "init", "-q", "-b", "main")
        for name, value in (("user.name", "t"), ("user.email", "t@example.com")):
            git(self.origin, "config", name, value)
            monkeypatch.setenv(f"GIT_COMMITTER_{name[5:].upper()}", value)
            monkeypatch.setenv(f"GIT_AUTHOR_{name[5:].upper()}", value)
        kernel_less = self.origin / KERNEL.format("0")
        kernel_less.parent.mkdir(parents=True)
        kernel_less.write_text(schema())
        git(self.origin, "add", ".")
        git(self.origin, "commit", "-qm", "main")
        monkeypatch.setenv("WORK_BRANCH", BRANCH)
        monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")

    def download_results(self, _, run_id, directory):
        run = next(run for run in self.runs if run.id == run_id)
        run.download_artifact(run.artifacts.get("results", {}), directory)

    def finish_kernels(self, id, kernels, measured_only=False):
        """A finished kernel run with a measured kernel for each path and speedup."""
        measured = {path: schema(speedup) for path, speedup in kernels.items()}
        kernels = {path: schema() for path in kernels}
        self.runs.append(
            Run(id, {"measured-schemas": measured, **({} if measured_only else {"kernels": kernels})})
        )

    def prepare(self, **fields):
        """The plan job. Returns the prepared state."""
        run_id = 100 + len(self.runs)
        self.job = self.directory / str(run_id)
        # A run that was refused leaves its directory.
        self.monkeypatch.chdir(self.directory)
        shutil.rmtree(self.job, ignore_errors=True)
        subprocess.run(["git", "clone", "-q", self.origin, self.job], check=True)
        self.monkeypatch.chdir(self.job)
        self.monkeypatch.setenv("GITHUB_RUN_ID", str(run_id))
        self.monkeypatch.setenv("GITHUB_SHA", git(self.origin, "rev-parse", "main"))
        self.monkeypatch.setenv("GITHUB_WORKFLOW", "inference-worker")
        self.monkeypatch.setenv("GITHUB_OUTPUT", str(self.job / "output"))
        self.monkeypatch.setenv("SHEPHERD_RESULTS", str(self.job / "results"))
        targets = json.dumps([{**TARGET, **fields}])
        self.monkeypatch.setenv("INPUTS", json.dumps({"targets": targets, "issue": "1"}))
        InferenceWorker().main(["plan"])
        prepare.main()
        self.monkeypatch.setenv(
            "GROUP_TARGETS", json.dumps(json.loads(Path("plan.json").read_text())["targets"])
        )
        return json.loads(Path("prepared/state.json").read_text())

    def run(self, **fields):
        """All jobs of one run. Returns the details of its result."""
        self.prepare(**fields)
        assert InferenceWorker().main(["run"]) == 0
        result = json.loads(Path("results/e2e.json").read_text())
        artifacts = {"results": {}}
        for file in Path("results").rglob("*.json"):
            artifacts["results"][str(file.relative_to("results"))] = file.read_text()
        if fields.get("mode") not in ("acceptance", "delivery"):
            assert self.commit().returncode == 0
            artifacts["round"] = {"round.json": Path("round.json").read_text()}
        self.runs.append(Run(int(os.environ["GITHUB_RUN_ID"]), artifacts, "e2e"))
        self.outcome, self.reason = result["outcome"], result["reason"]
        return result["details"]

    def add_interface(self, path, text="op\n"):
        """What a plugin run does meanwhile: a commit of its own on the request's branch."""
        checkout = self.directory / "plugin"
        subprocess.run(["git", "clone", "-qb", BRANCH, self.origin, checkout], check=True)
        (checkout / path).parent.mkdir(parents=True, exist_ok=True)
        (checkout / path).write_text(text)
        git(checkout, "add", ".")
        git(checkout, "commit", "-qm", "op")
        git(checkout, "push", "-q")
        shutil.rmtree(checkout)

    def commit(self):
        script = SHEPHERD / "scenarios/inference/acceptance/commit_version.sh"
        done = subprocess.run(["bash", script, BRANCH, "e2e"], capture_output=True, text=True)
        Path("round.json").write_text(done.stdout)
        return done

    def report(self):
        InferenceWorker().main(["report"])
        return Path("report.md").read_text()

    def files(self):
        return git(self.origin, "ls-tree", "-r", "--name-only", BRANCH).splitlines()
