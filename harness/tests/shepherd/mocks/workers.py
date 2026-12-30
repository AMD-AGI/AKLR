"""What the Workers do on a GPU or with a model: the kernels and interfaces that agents write, and the benchmark."""

import json
import subprocess
from pathlib import Path

from common.worker.result import Outcome, Result
from mocks.inference_request import schema
from mocks.issue_167 import ENDINGS, METRICS, NOISE, SAME_POINTS
from mocks.samples import tokens_of
from scenarios.inference.workers.version import PREPARED, VERSION, StepError, target_files
from scenarios.inference.workers.workload import NotServedError, group_directory
from scenarios.kernel.workers.kernel.checkpoint import read_checkpoint, write_checkpoint

KERNEL = "aklr/plugins/replay/impls/flydsl/{}/0.json"


class RecordedWorkload:
    """Stands in for WorkloadCli: answers with the gains of `round`."""

    round = None
    # What the first round exports, as the Points by path.
    schemas = {}
    result_of_accuracy = "pass"
    # The next of these raises it, as a machine that breaks down.
    failures = []

    def __init__(self, target, directory):
        self.is_acceptance = getattr(target, "mode", "round") != "round"

    def measure(self, previous, new=None, *, confirm=(), repeats=1):
        if self.failures:
            raise RuntimeError(self.failures.pop())
        if new is None:
            return describe((None,) * len(METRICS))
        if self.is_acceptance:
            return describe((self.round.total_gain, 0.05, 0.05))
        not_served = [kernel.path for kernel in confirm if target_of(kernel.path) in self.round.not_served]
        if not_served:
            raise NotServedError(not_served)
        added = [target_of(kernel.path) for kernel in new.kernels if kernel not in previous.kernels]
        if len(added) > 1:
            return describe(self.round.together)
        name = added[0] if added else self.round.interface
        gains = self.round.alone[name] if added else self.round.interface_gains
        return describe(gains, is_within_noise=name in self.round.within_noise)

    def list_calls(self, version):
        return {"served": [{"contract": "moe_gate@1.0", "calls": 40}], "fallbacks": []}

    def measure_everywhere(self, previous, new):
        return {"48": self.measure(previous, new)}

    def profile(self, version):
        Path("traces").mkdir()

    def export_schemas(self, version, language):
        for path, points in self.schemas.items():
            (VERSION / path).parent.mkdir(parents=True, exist_ok=True)
            (VERSION / path).write_text(empty_schema(path, points))
        return self.schemas

    def accuracy(self, version):
        return self.result_of_accuracy


def empty_schema(path, points):
    """A schema that needs a kernel."""
    contract = f"{Path(path).parts[-5]}@1.0"
    kernel = {"language": "flydsl", "entry_point": "", "sources": []}
    workloads = [{"axes": point} for point in points]
    return json.dumps({"contract_id": contract, "kernel": kernel, "workloads": workloads})


def describe(gains, is_within_noise=False):
    """The gains as WorkloadCli.measure returns them."""
    noises = [max(noise, abs(gain)) for noise, gain in zip(NOISE, gains)] if is_within_noise else NOISE
    return {
        metric: {"gain": gain, "noise": noise, "value": 1.0}
        for metric, gain, noise in zip(METRICS, gains, noises)
    }


def target_of(path):
    """The target that wrote the kernel at the path."""
    return Path(path).parent.name


class Campaign:
    """Stands in for the agents and for accept_kernel: the kernel is ready at once, or the target ends as `endings` says."""

    speedups = {}
    # How the next runs of a target end, before it succeeds.
    endings = {}

    def __init__(self, target):
        self.target = target

    def run(self):
        id = self.target.id
        ending = self.endings[id].pop(0) if self.endings.get(id) else "success"
        if ending == "failure":
            raise RuntimeError("the kernel is still wrong after the agent's repair")
        if ending == "interrupted":
            write_checkpoint(id, {"rounds": 3})
            return Result(target=self.target, outcome=Outcome.INTERRUPTED, reason="the machine's time is up")
        if id in self.endings and "interrupted" in ENDINGS[id]:
            assert read_checkpoint(id)[0] == {"rounds": 3}
        speedup, path = self.speedups[id], KERNEL.format(id)
        tokens = tokens_of(id)
        contract = f"{SAME_POINTS.get(id, id)}@1.0"
        for directory, text in (
            ("kernels", schema(m=tokens, contract=contract)),
            ("measured", schema(speedup, m=tokens, contract=contract)),
        ):
            file = Path("results", directory, path)
            file.parent.mkdir(parents=True)
            file.write_text(text)
        point = {"kernel": path, "axes": {"m": tokens}, "accuracy": "passed", "speedup": speedup}
        point |= {"over_served": None, "microseconds": None}
        details = {"points": [point], "delivered": path}
        reason = "no direction left to try"
        return Result(target=self.target, outcome=Outcome.SUCCESS, reason=reason, details=details)


class Interface:
    """Stands in for PluginCheck: the interface that an agent wrote is in the version, and the workload calls it."""

    # Why the next interfaces are refused, before one is good.
    refusals = []

    def __init__(self, target, directory):
        self.target = target
        self.op = f"aklr/plugins/replay/{target.id}"
        self.points = [{"m": tokens_of(target.id)}]

    def run(self):
        if self.refusals:
            calls = [{"contract": "moe_gate@1.0", "reason": "no_kernel"}]
            files = target_files(self.target)
            files.mkdir(parents=True)
            (files / "calls.json").write_text(json.dumps({"served": [], "fallbacks": calls}))
            raise StepError(self.refusals.pop())
        schema = f"{self.op}/impls/flydsl/{Path(self.op).name}/0.json"
        for path, text in {
            f"{self.op}/contract.py": '"""A made-up interface."""\n',
            schema: empty_schema(schema, self.points),
        }.items():
            (VERSION / path).parent.mkdir(parents=True, exist_ok=True)
            (VERSION / path).write_text(text)
        # The commit takes the paths that this returns.
        subprocess.run(["git", "-C", VERSION, "add", self.op], check=True)
        return {schema: self.points}


def prepare_benchmark(package, workload, commit):
    """Stands in for the plan of a benchmark, which needs the registry of its image."""
    group = PREPARED / package / group_directory(workload)
    group.mkdir(parents=True)
    (group / "execution.json").write_text("{}")
    return {"framework": {"id": "sglang"}, "recipe": {}, "image": {"run": "image"}}
