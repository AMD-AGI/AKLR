"""The only place that runs AKLR's benchmarks: `python3 -m workload`, and `python3 -m accuracy` for final acceptance."""

import json
import os
import re
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from common.worker.target import Target
from scenarios.inference.acceptance.metrics import compare_repetitions
from scenarios.inference.workers.version import (
    MEASURED,
    PREPARED,
    SETTINGS,
    VERSION,
    StepError,
    copy_measurements,
    run_in_version,
)

# The id of every end-to-end step, so that a request never has two at once. No other target may have it.
E2E_TARGET_ID = "e2e"
# run_on_version.sh puts it there.
TRACELENS = Path("/tmp/tracelens")
TRACES = Path("traces")
NOT_SERVED = 3
SERVER_LOG_LINES = 200
LOAD_POLL = "GET /v1/loads"
ACCURACY_CONFIG = Path(__file__).resolve().parents[6] / "benchmarks/accuracy/accuracy.yaml"


@dataclass(frozen=True, kw_only=True)
class WorkloadTarget(Target):
    # <model>/<target>/<framework>/<workload>, as benchmarks/e2e_perf/e2e.yaml defines it.
    workload: str
    concurrency: int

    def validate(self):
        super().validate()
        is_workload = isinstance(self.workload, str) and self.workload.count("/") == 3
        self.check(is_workload, "workload", "<model>/<target>/<framework>/<workload>")
        is_count = type(self.concurrency) is int and self.concurrency > 0
        self.check(is_count, "concurrency", "a positive integer")


class WorkloadError(RuntimeError):
    """The benchmark has no result, which says nothing about the versions."""


class VersionError(WorkloadError):
    """The new version does not run the workload."""


class NotServedError(WorkloadError):
    """AKLR serves some of the new kernels to no call, so the versions do not differ in them."""

    def __init__(self, paths):
        super().__init__(f"not served: {', '.join(paths)}")
        self.paths = paths


class NotMeasuredError(WorkloadError):
    """The workload calls kernels that AKLR does not serve for want of measurements."""

    def __init__(self, contracts):
        super().__init__(f"kernels without measurements: {', '.join(contracts)}")


class WorkloadCli:
    def __init__(self, target, directory):
        self.target = target
        self.directory = directory
        self.runs = 0
        # The versions that were measured, each with the log of its last server.
        self.server_logs = []
        # What export_calls saw last: the calls of AKLR's routes and ops, and how each ended.
        self.calls = {}

    def measure(self, previous, new=None, *, confirm=(), repeats=1):
        """Each metric's `gain`, `noise` and `value` at the request's concurrency, `new` over `previous`.

        `noise` is None with one repetition. Without `new` the gains are None.
        """
        concurrency = ["--concurrency", self.target.concurrency]
        options = [*concurrency, "--repeats", repeats]
        return self._measure(options, previous, new, confirm)[str(self.target.concurrency)]

    def measure_everywhere(self, previous, new):
        """The same, once at every concurrency the workload defines, by concurrency."""
        return self._measure([], previous, new)

    def profile(self, version, windows=None):
        """Save the traces of the version, and its server's log without the profiler where this run measured it.

        `windows` has the steps to capture of a phase, where they are not the benchmark's own. An incomplete capture is
        repeated once.
        """
        options = ["--concurrency", self.target.concurrency, "--tracelens", TRACELENS]
        for phase, steps in (windows or {}).items():
            options += [f"--{phase}-steps", steps]
        try:
            _, out = self._run("profile", options, version)
        except WorkloadError as error:
            print(f"The capture is repeated: {error}", flush=True)
            _, out = self._run("profile", options, version)
        TRACES.mkdir(exist_ok=True)
        shutil.move(out / "traces", TRACES / "traces")
        shutil.copy(out / "manifest.json", TRACES)
        logs = [log for measured, log in self.server_logs if measured == version]
        if logs:
            (TRACES / "server.log").write_text(hide_machine(logs[-1].read_text(errors="replace")))

    def list_calls(self, version):
        """The calls that AKLR sees while the version runs the workload, and how each ended."""
        _, out = self._run("served", ["--concurrency", self.target.concurrency], version)
        return json.loads((out / "served.json").read_text())["A"]

    def export_calls(self, version, directory):
        """Record in the directory every call that AKLR sees while the version runs the workload.

        A kernel that is not served because it has no measurements is an error.
        """
        export = {"env": {"AKLR_EXPORT": "1", "AKLR_EXPORT_DIR": str(directory)}}
        self.calls = self.list_calls(version.with_setting(export))
        unmeasured = {
            call["contract"] for call in self.calls["fallbacks"] if call["reason"] == "not_measured"
        }
        if unmeasured:
            raise NotMeasuredError(sorted(unmeasured))

    def export_schemas(self, version, language, changed=None):
        """Add to VERSION schemas without a kernel for the called Points that no file has. Returns the Points by path.

        `changed` limits them to the ops of an interface's changed files. Their called Points count as well when a
        schema without a kernel has them already, as after a fix of an interface.
        """
        ops = None if changed is None else ops_of_interface(changed)
        calls, schemas = self.directory / "calls", self.directory / "schemas"
        self.export_calls(version, calls)
        existing = {} if ops is None else take_empty_schemas(ops)
        try:
            run_in_version(
                "export", "aklr", "export", "--from", calls, "--to", schemas, "--language", language
            )
        finally:
            for path, text in existing.items():
                (VERSION / path).write_text(text)
        exported = {}
        for file in sorted(schemas.rglob("*.json")):
            path = file.relative_to(schemas)
            op = find_op(path.parts[0])
            if ops is None or op in ops:
                points = read_points(file.read_text())
                target = find_schema(existing, path.parent.name, points)
                if not target:
                    target = op.parent / path
                    (VERSION / target).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(file, VERSION / target)
                exported[str(target)] = points
        if exported:
            run_in_version("export check", "aklr", "export", "check")
        return exported

    def accuracy(self, version):
        """The verdict of the accuracy benchmark on the version, which VERSION has: `pass` when it holds."""
        # The benchmark serves its reference and the version with one recipe, so it cannot judge a setting.
        if (VERSION / SETTINGS).is_file():
            return "unknown with the kept settings"
        # Its server does not get AKLR_MEASURED_DIR. The measured schemas take the place of the committed ones.
        if version.measured_from:
            copy_measurements(version.measured_from, VERSION)
        if (VERSION / MEASURED).is_dir():
            shutil.copytree(VERSION / MEASURED, VERSION, dirs_exist_ok=True)
        plan = (PREPARED / "accuracy").resolve()
        group = group_directory(self.target.workload)
        results, site = (self.directory / f"accuracy-{name}" for name in ("results", "site"))
        env = {**os.environ, "AKLR_EXECUTION_FILE": str(plan / group / "execution.json")}
        options = [
            "--plan",
            plan / group / "plan.json",
            "--out",
            results / group,
            "--work",
            self.directory / "lm-eval",
        ]
        # A failed sweep is an error in the report.
        self._call("accuracy", "sweep", ["--in-container", *options], env=env)
        self._call(
            "accuracy", "report", ["--plan", plan / "manifest.json", "--results", results, "--out", site]
        )
        (verdict,) = json.loads((site / "manifest.json").read_text())["groups"]
        return verdict["status"]

    def _measure(self, options, previous, new, confirm=()):
        versions = [previous] if new is None else [previous, new]
        results, out = self._run("measure", options, *versions, confirm=confirm)
        for label, version in zip("AB", versions):
            logs = out.glob(f"repetitions/*-{label}/server.log")
            self.server_logs += [(version, log) for log in sorted(logs, key=repetition_of)]
        return compare_repetitions(results["repetitions"])

    def _run(self, command, options, *versions, confirm=()):
        """The results of a command on new checkouts of the versions, and its output directory."""
        self.runs += 1
        directory = self.directory / str(self.runs)
        out = directory / "out"
        options = [*options, "--workload", self.target.workload, "--out", out]
        granted = {"arguments": {}, "env": {}}
        for index, version in enumerate(versions):
            is_new = index == 1
            checkout = directory / f"version-{index}"
            checkout.mkdir(parents=True)
            options += ["--version", version.create(checkout, confirm if is_new else ())]
            for section, settings in json.loads((checkout / "grant.json").read_text()).items():
                for name, value in settings.items():
                    granted[section].setdefault(name, []).append(value)
        grant = directory / "grant.json"
        grant.write_text(json.dumps(granted))
        options += ["--grant", grant]
        done = self._call("workload", command, options)
        file = out / "results.json"
        results = json.loads(file.read_text()) if file.is_file() else {}
        if done.returncode:
            print_last_server_log(out)
            raise describe_failure(done, results)
        return results, out

    def _call(self, package, command, options, env=None):
        command = [sys.executable, "-m", package, command, *map(str, options)]
        done = subprocess.run(command, cwd=VERSION / "benchmarks", env=env, stderr=subprocess.PIPE, text=True)
        print(done.stderr or "", file=sys.stderr, flush=True)
        return done


def find_op(name):
    """The directory of the op in VERSION, relative to it."""
    found = [contract.parent for contract in (VERSION / "aklr/plugins").rglob(f"{name}/contract.py")]
    if len(found) != 1:
        raise StepError(f"{len(found)} directories under aklr/plugins hold the op {name}")
    return found[0].relative_to(VERSION)


def ops_of_interface(changed):
    """The directories of the ops that the changed files belong to. A route outside an op serves those it imports."""
    plugins = Path("aklr/plugins")
    ops = {contract.parent.relative_to(VERSION) for contract in (VERSION / plugins).rglob("contract.py")}
    found = set()
    for path in map(Path, changed):
        own = {op for op in ops if path.is_relative_to(op)}
        if not own and path.is_relative_to(plugins) and path.suffix == ".py" and (VERSION / path).is_file():
            text = (VERSION / path).read_text()
            own = {op for op in ops if re.search(rf"^\s*(from|import) {'[.]'.join(op.parts)}\b", text, re.M)}
        found |= own
    return found


def take_empty_schemas(ops):
    """Remove the ops' schemas without a kernel. Returns their texts by path."""
    texts = {}
    for file in sorted((VERSION / "aklr/plugins").rglob("impls/**/*.json")):
        path = file.relative_to(VERSION)
        text = file.read_text()
        if Path(str(path).split("/impls/")[0]) in ops and not json.loads(text)["kernel"]["sources"]:
            texts[path] = text
            file.unlink()
    return texts


def find_schema(texts, name, points):
    """The path of the schema of that name that has all the Points, or None."""
    for path, text in texts.items():
        if path.parent.name == name and all(point in read_points(text) for point in points):
            return path
    return None


def read_points(schema_text):
    return [workload["axes"] for workload in json.loads(schema_text)["workloads"]]


def print_last_server_log(out):
    """The end of the newest server's log, without the machine's name: the repository may be public."""
    logs = sorted(out.rglob("server.log"), key=lambda log: log.stat().st_mtime)
    if logs:
        # The profile polls the load many times a second, which would hide what the engine said last.
        lines = [line for line in logs[-1].read_text(errors="replace").splitlines() if LOAD_POLL not in line]
        print(hide_machine("\n".join(lines[-SERVER_LOG_LINES:])), flush=True)


def repetition_of(log):
    """The number of a measurement, from its directory `<number>-<version>`."""
    return int(log.parent.name.split("-")[0])


def hide_machine(text):
    return text.replace(socket.gethostname(), "the machine")


def describe_failure(done, results):
    error = results.get("error") or (done.stderr or "").strip() or f"it ended with {done.returncode}"
    not_served = [kernel["path"] for kernel in results.get("served", {}).get("B", []) if not kernel["served"]]
    if done.returncode == NOT_SERVED and not_served:
        return NotServedError(not_served)
    repetitions = results.get("repetitions") or [{"version": None}]
    # The version B is named when it fails before its first repetition.
    if repetitions[-1]["version"] == "B" or "version B" in error:
        return VersionError(error)
    return WorkloadError(error)


def check_workloads(targets):
    """Raise ValueError when the benchmarks of the main checkout cannot run a target, or the targets differ in their workload.

    The plan job prepares one image and one runner for the run, which are the workload's.
    """
    workloads = sorted({target.workload for target in targets})
    if len(workloads) > 1:
        raise ValueError(
            f"the targets of a run have one workload, and another one a run of its own: {workloads}"
        )
    for target in targets:
        check_workload(target)


def check_workload(target):
    """Raise ValueError when the benchmarks of the main checkout cannot run the target."""
    command = [sys.executable, "-m", "workload", "show", "--workload", target.workload]
    command += ["--concurrency", str(target.concurrency)]
    shown = subprocess.run(command, cwd="benchmarks", capture_output=True, text=True)
    if shown.returncode:
        raise ValueError(shown.stderr.strip()[-500:])


def check_accuracy(target):
    """Raise ValueError when the accuracy benchmark does not have the target's model."""
    import yaml  # not on every machine that reports

    model, hardware, framework, _ = target.workload.split("/")
    models = yaml.safe_load(ACCURACY_CONFIG.read_text())["models"]
    if framework not in models.get(model, {}).get("targets", {}).get(hardware, {}).get("frameworks", []):
        raise ValueError(f"benchmarks/accuracy/accuracy.yaml has no {model} on {hardware} with {framework}")


def group_directory(workload):
    """Where the benchmarks' plans keep the workload's model."""
    model, target, framework, _ = workload.split("/")
    return Path("models", model, "targets", target, "frameworks", framework)
