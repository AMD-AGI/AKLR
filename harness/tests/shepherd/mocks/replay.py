"""A request from its label to the end: every run has a checkout of its own, in which the scripts of its jobs run."""

import json
import subprocess
from pathlib import Path

from common.dispatch import ask_shepherd
from common.github import BOT
from common.progress.dashboard import MARKER, refresh_dashboard
from common.progress.snapshots import download_checkpoints
from common.worker_run import worker_runs
from mocks.github import SHEPHERD, GitHub
from mocks.inference_request import BRANCH, Request, git
from mocks.issue_167 import ENDINGS, LOAD
from mocks.samples import hotspot, tokens_of
from mocks.workers import Campaign, Interface, RecordedWorkload, prepare_benchmark
from scenarios.inference import inference_scenario, plugin_scenario, prepare
from scenarios.inference.experiment_scenario import ExperimentScenario
from scenarios.inference.inference_scenario import InferenceScenario
from scenarios.inference.plugin_scenario import PluginScenario
from scenarios.kernel import kernel_scenario
from scenarios.kernel.kernel_scenario import KernelScenario

E2E = {"id": "e2e", **LOAD, "goal": 0.10}
SCENARIOS = {
    "kernel-campaign.yml": KernelScenario,
    "plugin-campaign.yml": PluginScenario,
    "inference-campaign.yml": InferenceScenario,
    "experiment-campaign.yml": ExperimentScenario,
}


class Replay(GitHub):
    """GitHub, on which the jobs of the Workers run too, each run in a checkout of its own."""

    def __init__(self, monkeypatch, directory):
        super().__init__(monkeypatch, directory)
        self.request = Request(directory, monkeypatch)
        self.drawn = 0
        self.last_round = None

    # What the workflows do.

    def label(self):
        event = {
            "issue": {"number": 42},
            "label": {"name": "shepherd"},
            "sender": {"login": "ann"},
        }
        ask_shepherd(self, event)

    def decide(self, *work):
        """The round of Shepherd that was started: it dispatches the work and ends. Returns the runs or their refusals."""
        (id,) = [
            id for id, run in self.runs.items() if run["path"] == SHEPHERD and run["status"] != "completed"
        ]
        assert self.continued() == self.last_round
        self.runs[id].update(status="in_progress", began_at=self.tick())
        started = [self.start(workflow, target, why) for workflow, target, why in work]
        self.end(id)
        self.last_round = str(id)
        return started

    def start(self, workflow, target, why):
        """The plan job of a Worker. Returns its run, or why it was refused."""
        main = git(self.request.origin, "rev-parse", "main")
        id = self.dispatch(target["id"], commit=main)
        if isinstance(id, str):
            return id
        self.runs[id]["path"] = workflow
        subprocess.run(["git", "clone", "-q", self.request.origin, self.checkout(id)], check=True)
        self.enter(id)
        inputs = {"issue": "42", "targets": json.dumps([target]), "reason": why}
        self.monkeypatch.setenv("INPUTS", json.dumps(inputs))
        download_checkpoints([run for run in worker_runs(self, 42) if run.id < id], Path("checkpoints"))
        SCENARIOS[workflow]().main(["plan"])
        self.upload(id, "plan", "plan.json")
        if workflow != "kernel-campaign.yml":
            prepare.main()
        self.draw()
        return id

    def work(self, id):
        """The other jobs of the Worker, and what its end starts."""
        self.enter(id)
        workflow = self.runs[id]["path"]
        scenario = SCENARIOS[workflow]()
        (target,) = json.loads(Path("plan.json").read_text())["targets"]
        self.monkeypatch.setenv("GROUP_TARGETS", json.dumps([target]))
        has_failed = scenario.main(["run"])
        self.upload(id, "snapshot-0-1-final", "results")
        if workflow == "kernel-campaign.yml":
            for name, directory in (("kernels", "kernels"), ("measured-schemas", "measured")):
                self.upload(id, name, f"results/{directory}")
        elif not has_failed and target.get("mode", "round") == "round":
            script = Path(prepare.__file__).with_name("commit_version.sh")
            command = ["bash", script, BRANCH, target["id"]]
            Path("round.json").write_text(
                subprocess.run(command, check=True, capture_output=True, text=True).stdout
            )
            if target["id"] == "e2e":
                self.upload(id, "round", "round.json")
        scenario.main(["report"])
        assert target["id"] in Path("report.md").read_text()
        self.end(id, "failure" if has_failed else "success")
        self.wake()
        self.draw()
        return json.loads(Path("results", f"{target['id']}.json").read_text()) if not has_failed else None

    def checkout(self, id):
        return self.directory / f"run-{id}"

    def enter(self, id):
        self.monkeypatch.chdir(self.checkout(id))
        for name, value in {
            "GITHUB_RUN_ID": id,
            "GITHUB_SHA": self.runs[id]["head_sha"],
            "GITHUB_WORKFLOW": self.runs[id]["path"].removesuffix(".yml"),
            "GITHUB_OUTPUT": self.checkout(id) / "output",
            "SHEPHERD_RESULTS": self.checkout(id) / "results",
            "SHEPHERD_EARLIER_CHECKPOINTS": self.checkout(id) / "checkpoints",
        }.items():
            self.monkeypatch.setenv(name, str(value))

    def upload(self, id, name, path):
        """As actions/upload-artifact, which ignores a missing directory."""
        path = Path(path)
        root = path if path.is_dir() else path.parent
        files = [file for file in path.rglob("*") if file.is_file()] if path.is_dir() else [path]
        if path.exists():
            self.artifacts[id][name] = {str(file.relative_to(root)): file.read_text() for file in files}

    def draw(self):
        """The dashboard as people see it now."""
        refresh_dashboard(self, 42, self.directory / "cache")
        (body,) = [comment["body"] for comment in self.comments if comment["body"].startswith(MARKER)]
        self.drawn += 1
        (self.directory / f"dashboard-{self.drawn:02}.md").write_text(body)
        return body

    # The API, with the comments that the dashboard changes.

    def say(self, body, author="ann", type="User"):
        super().say(body, author, type)
        self.comments[-1]["html_url"] = f"https://github.com/o/r/issues/42#{len(self.comments)}"

    def send(self, method, path, body):
        if method == "PATCH":
            self.comments[int(path.split("/")[-1]) - 1].update(body)
        elif path == "issues/42/comments":
            self.say(body["body"], BOT, "Bot")
        else:
            super().send(method, path, body)


def create_replay(monkeypatch, directory):
    """The replay, with every stand-in in its place."""
    replay = Replay(monkeypatch, directory)
    for name, value in {
        "GITHUB_REPOSITORY": replay.name,
        "INFERENCE_RUNNER": "gpu",
        "MODEL_BASE_URL": "",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(prepare, "Repository", lambda name: replay)
    monkeypatch.setattr(prepare, "prepare_benchmark", prepare_benchmark)
    monkeypatch.setattr(inference_scenario, "WorkloadCli", RecordedWorkload)
    monkeypatch.setattr(plugin_scenario, "PluginCheck", Interface)
    monkeypatch.setattr(kernel_scenario, "KernelCampaign", Campaign)
    monkeypatch.setattr(kernel_scenario, "start_model_proxy", lambda *_: "")
    # These read AKLR's files, which the checkouts do not have.
    monkeypatch.setattr(kernel_scenario, "check_files", lambda target: None)
    monkeypatch.setattr(inference_scenario, "check_accuracy", lambda target: None)
    for scenario in (inference_scenario, plugin_scenario):
        monkeypatch.setattr(scenario, "check_workload", lambda target: None)
    monkeypatch.setattr(Campaign, "endings", {id: list(endings) for id, endings in ENDINGS.items()})
    return replay


def kernel(id):
    points = [{"m": tokens_of(id)}]
    schema = f"aklr/plugins/replay/impls/flydsl/{id}/0.json"
    served = [{"axes": points[0], "microseconds": 41.3}]
    target = {"id": id, "schema": schema, "points": points, "served": served, "hotspot": id}
    return "kernel-campaign.yml", target, f"{id} is a hotspot"


def interface(id):
    target = {"id": id, **LOAD, "hotspot": hotspot(id.removeprefix("plugin-"))}
    return "plugin-campaign.yml", target, f"{id} has no interface"


def end_to_end(**fields):
    return "inference-campaign.yml", {**E2E, **fields}, "every step before it has ended"
