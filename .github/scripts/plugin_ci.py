# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What CI does around an evaluation of a plugin's kernels. docs/ci.md, section 5, tells the rules.

plan: choose the kernels to evaluate, and the machines.
summarize: tell a reviewer of the evaluation of one job. Fail if a kernel is wrong.
judge-speed: fail if a kernel is fast enough on no machine.
publish: put the results where the runtime reads them.

Each writes a page to stdout, as Markdown.
"""

import argparse
import ast
import functools
import json
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from failed_tasks import failed_tasks

from aklr.core.kernel import Kernel, TaskResult, WorkloadResult, qualified, speedup
from aklr.core.kernel.build import AOT_DIR, artifact_path
from aklr.core.kernel.result import MIN_SPEEDUP
from aklr.core.operator.utils import hash_code
from aklr.core.platform.device import Arch, Machine
from aklr.evaluation.report import _dumps as dump_results
from aklr.evaluation.runner import hashes_of, read_kernel
from aklr.evaluation.tasks import TASKS


@dataclass(frozen=True, kw_only=True)
class Plugin:
    """A plugin whose kernels CI evaluates, and what of stack.json that takes."""

    name: str
    image: str  # the key of the image, or of an image for each arch
    stack: tuple[str, ...]  # the keys that the results depend on
    ships: tuple[str, ...]  # the plugins whose kernels its wheel has: all that are used where it is

    @property
    def directory(self) -> Path:
        """Name the plugin's directory from the repository's root."""
        return Path("aklr/plugins", self.name)


PLUGINS = {
    plugin.name: plugin
    for plugin in (
        Plugin(name="aiter", image="aiter_image", stack=("aiter", "aiter_image"), ships=("aiter",)),
        Plugin(name="sglang", image="sglang_image", stack=("sglang_image",), ships=("sglang", "aiter")),
        Plugin(name="vllm", image="vllm_image", stack=("vllm_image",), ships=("vllm", "aiter")),
    )
}
# the label of the runner of each machine CI has. scripts/setup_ci_runner.sh sets one up
RUNNERS = {Machine.MI300X: "aklr-gpu-mi300x", Machine.MI355X: "aklr-gpu-mi355x"}
# the runner of each task that has a job of its own. Another, as a new one, runs on every machine of RUNNERS.
# Only a task without needs_gpu, which the runtime does not require (REQUIRED_TASKS), can be here
PLACEMENTS: dict[str, str] = {}
LEFT_OUT = ("race",)  # the tasks that CI does not run: docs/rules.md
# the tools that a task runs and the images lack, each installed by .github/actions/setup-<tool>. Not in the
# task's class: a change to aklr/evaluation makes every kernel's results stale
TOOLS = {"race": ("rocjitsu",), "waitcheck": ("rocjitsu",)}
EVAL_LABEL = "ci:eval"
DEFINITION = ("operator.py", "reference.py", "baseline.py", "initializer.py")
SOFT_MIN_SPEEDUP = 1.03  # for an existing workload, less than MIN_SPEEDUP because timings vary
# how aklr/evaluation/runner.py says that this environment cannot test a kernel
SKIPPED = re.compile(r"(\w+) is not tested: (.+)")
# how aklr/core/kernel/build.py says that it loaded a kernel compiled ahead, and that it could not
LOADED_AHEAD = re.compile(r"kernel (\w+) is compiled ahead$", re.MULTILINE)
NOT_LOADED_AHEAD = re.compile(r"kernel (\w+) is compiled ahead, but does not load")

Workload = dict[str, Any]  # as a kernel's file has it


def write_page(title: str, text: str, sections: dict[str, list[str]]) -> None:
    """Write a page to stdout: a text, then the sections that have entries."""
    lines = [f"### {title}", "", text, ""]
    for name, entries in sections.items():
        if entries:
            lines += [f"**{name}**", "", *entries, ""]
    sys.stdout.write("\n".join(lines))


# ---- plan ----


def find_kernel_files(paths: list[Path], plugin: Plugin) -> list[Path]:
    """List the plugin's kernel files that paths, given from the repository's root, are or hold.

    Paths of another plugin that CI evaluates are left to its own evaluation.

    Raises:
        ValueError: A path is in the directory of none of PLUGINS, or holds no kernel.
    """
    found: set[Path] = set()
    directories = [other.directory for other in PLUGINS.values()]
    for path in paths:
        if ".." in path.parts or not any(map(path.is_relative_to, directories)):
            known = " or ".join(map(str, directories))
            raise ValueError(f"{path} is not under {known}: give paths from the repository's root")
        if not path.is_relative_to(plugin.directory):
            continue
        files = [path] if path.is_file() else path.rglob("*.json")
        kernels = {file for file in files if file.suffix == ".json" and file.parent.parent.name == "impls"}
        if not kernels:
            raise ValueError(f"{path} holds no kernel, which is a file impls/<arch>/<id>.json")
        found |= kernels
    return sorted(found)


@functools.cache
def find_files_changed_since(base: str, plugin: Plugin) -> frozenset[str]:
    """List the files that differ from a commit to HEAD in what the plugin's results depend on."""
    return frozenset(name for name in _names_changed_since(base) if _differs(Path(name), base, plugin))


def _differs(file: Path, base: str, plugin: Plugin) -> bool:
    if file.suffix != ".py" and file.name != "stack.json" and file.parent.parent.name != "impls":
        return True
    before, now = _text_at(base, file), _text_at("HEAD", file)
    return before is None or now is None or _content(file, before, plugin) != _content(file, now, plugin)


def _content(file: Path, text: str, plugin: Plugin) -> Any:
    """Take from a file what results depend on: no comments, and no description of a kernel."""
    if file.suffix == ".py":
        return hash_code(text)
    data = json.loads(text)
    if file.name == "stack.json":
        return [data[key] for key in plugin.stack]
    # precompile is not in the hash, but it is what the kernel is compiled ahead by
    return data["operator"], _code_hash(data), data.get("precompile"), data["workloads"]


def changes_wheel(file: str, plugin: Plugin) -> bool:
    """Tell whether a change to a file may change what the plugin's wheel has compiled, or break its build."""
    path = Path(file)
    if path.is_relative_to("aklr/plugins") and len(path.parts) > 3 and path.parts[2] not in plugin.ships:
        return False
    if path.parts[0] == "aklr":
        return path.suffix != ".md" and "results" not in path.parts
    return path.parts[0] == ".github" or file in {"stack.json", "pyproject.toml", "MANIFEST.in"}


def is_stale(kernel: Path, changed: frozenset[str]) -> bool:
    """Tell whether the changed files make a kernel's results stale."""
    if "stack.json" in changed or any(
        file.startswith(("aklr/core/", "aklr/evaluation/")) and not file.endswith(".md") for file in changed
    ):
        return True
    workloads = json.loads(kernel.read_text())["workloads"]
    traces = {trace for workload in workloads for trace in workload.get("traces", [])}
    depends_on = {str(kernel), *(str(kernel.parents[2] / trace) for trace in traces)}
    return not (depends_on | _find_definition_files(kernel.parents[2])).isdisjoint(changed)


@functools.cache
def _find_definition_files(directory: Path) -> frozenset[str]:
    """List the files that define an operator: DEFINITION, and what they import of the model they are in."""
    found: set[Path] = set()
    pending = [directory / name for name in DEFINITION]
    while pending:
        file = pending.pop()
        if file not in found:
            found.add(file)
            pending += _find_imports_of_model(file)
    return frozenset(map(str, found))


def _find_imports_of_model(file: Path) -> list[Path]:
    """List the files a file imports from its own model's directory, models/<model>, if it is in one."""
    if "models" not in file.parts or not file.is_file():
        return []
    model = Path(*file.parts[: file.parts.index("models") + 2])
    names = []
    for node in ast.walk(ast.parse(file.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module:
            names += [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
        elif isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
    files = [Path(*name.split(".")).with_suffix(".py") for name in names]
    return [imported for imported in files if imported.is_relative_to(model) and imported.is_file()]


def is_up_to_date(kernel: Path, machine: Machine) -> bool:
    """Tell whether the repository has a kernel's results on a machine, for each workload and the code of now.

    A change to aklr/core, aklr/evaluation or stack.json is not found: the results have no hash of them.
    """
    file = results_file(kernel, machine)
    if not file.is_file():
        return False
    results = json.loads(file.read_text())
    measured = [result["workload"] for result in results["results"]]
    workloads = workloads_of(json.loads(kernel.read_text()))
    return results["hashes"] == hashes_of(*read_kernel(kernel)) and all(map(measured.__contains__, workloads))


def workloads_of(data: dict[str, Any]) -> list[Workload]:
    """Read the workloads of a kernel from the JSON of its file, with the fields that it may leave out."""
    return [{"axes": {}, "inputs": {}} | workload for workload in data["workloads"]]


def results_file(kernel: Path, machine: str) -> Path:
    """Name the file the runtime reads a kernel's results on a machine from."""
    return kernel.parents[2] / "results" / kernel.parent.name / machine / f"{kernel.stem}.results.json"


def as_workload_results(results: dict[str, Any]) -> list[WorkloadResult]:
    """Read a kernel's result on each workload from the JSON of its <id>.results.json."""
    # qualified and speedup read the tasks alone, so a workload stays as the file has it
    return [
        WorkloadResult(workload=result["workload"], tasks=tuple(map(TaskResult.from_json, result["tasks"])))
        for result in results["results"]
    ]


def read_results(text: str | None, code_hash: str) -> list[WorkloadResult]:
    """Read a results file, if there is one and it is of this code: the runtime uses no other."""
    results = json.loads(text) if text else None
    return as_workload_results(results) if results and results["hashes"]["kernel"] == code_hash else []


@functools.cache
def read_kernels_at(commit: str, directory: Path, machine: Machine) -> list[dict[str, Any]]:
    """Read the kernels of a directory impls/<arch> as they are at a commit.

    Returns:
        The JSON of each kernel's file, with its file, its code_hash, and its speedups: each workload the
        runtime uses it on, and its speedup over the baseline there.
    """
    kernels = []
    for file in sorted(_files_at(commit, directory)):
        data = json.loads(_text_at(commit, Path(file)))
        data["workloads"] = workloads_of(data)
        code_hash = _code_hash(data)
        speedups = [
            (result.workload, speedup(result))
            for result in read_results(_text_at(commit, results_file(Path(file), machine)), code_hash)
            if qualified(result) and result.workload in data["workloads"]
        ]
        kernels.append(data | {"file": file, "code_hash": code_hash, "speedups": speedups})
    return kernels


def compare(kernel: Path, machine: Machine, base: str | None) -> dict[str, list[dict[str, Any]]]:
    """Find what a kernel is compared with on a machine, beside the baseline.

    Returns:
        existing: Its workloads that are not new. A kernel of the same code has them at base, under any name.
            Without a base, its results in the repository reach SOFT_MIN_SPEEDUP on them.
        incumbents: For each new workload that other kernels have results on at base, and that the change
            keeps, the fastest of them: the workload, the kernel's file and its speedup over the baseline.
    """
    data = json.loads(kernel.read_text())
    own = _code_hash(data)
    before, rivals = [], []
    if base is None:
        file = results_file(kernel, machine)
        results = read_results(file.read_text() if file.is_file() else None, own)
        before = [result.workload for result in results if (speedup(result) or 0) >= SOFT_MIN_SPEEDUP]
    else:
        kept = _find_code_hashes(kernel.parent)
        for other in read_kernels_at(base, kernel.parent, machine):
            if other["operator"] != data["operator"]:
                continue
            if other["code_hash"] == own:
                before += other["workloads"]
            elif other["code_hash"] in kept:
                rivals += [(times, other["file"], workload) for workload, times in other["speedups"]]
    existing, incumbents = [], []
    for workload in workloads_of(data):
        if any(_is_same(workload, other) for other in before):
            existing.append(workload)
        elif found := [(times, file) for times, file, other in rivals if _is_same(workload, other)]:
            times, file = max(found)
            incumbents.append({"workload": workload, "kernel": file, "speedup": times})
    return {"existing": existing, "incumbents": incumbents}


def plan(paths: list[Path], out: Path, base: str | None, labels: list[str] | None) -> int:
    """Write which kernels to evaluate into the directory out.

    Each is evaluated on every machine of its arch, and put through the tasks of PLACEMENTS once.

    <plugin>/kernels-<job>.txt: the kernels of a job, one a line. A job is named by its machine, or by its
        task.
    <plugin>/comparisons-<machine>.json: what compare finds of each.
    outputs.txt: the outputs of the job, each JSON.
        plugins: the plugins to build a wheel of, each its plugin, the image to build in, and jobs: the
            evaluations to run, as JSON in a string, each its name, tasks, more arguments of aklr
            evaluate, the TOOLS of its tasks, runner and image. A pull request has none without the label
            ci:eval, and its evaluations stop at the first kernel that fails. There is a wheel for
            evaluations to install, and where the changes since base may break it, with or without the label.
        evaluated: the names of the plugins that have evaluations.

    With a base, they are the kernels whose results the changes since that commit make stale, not those that a
    change before did. Without one, they are the kernels given by their own files, and of those in a directory
    the ones not up to date.
    """
    planned = [_plan_plugin(plugin, paths, out / plugin.name, base, labels) for plugin in PLUGINS.values()]
    outputs = {
        "plugins": [entry for entry in planned if entry],
        "evaluated": [entry["plugin"] for entry in planned if entry and entry["jobs"] != "[]"],
    }
    (out / "outputs.txt").write_text(
        "".join(f"{name}={json.dumps(value)}\n" for name, value in outputs.items())
    )
    return 0


def _plan_plugin(
    plugin: Plugin, paths: list[Path], out: Path, base: str | None, labels: list[str] | None
) -> dict[str, str] | None:
    """Plan for one plugin. Returns its entry in the output plugins, if it has a wheel to build."""
    kernels = find_kernel_files(paths, plugin)
    if base is not None:
        kernels = [kernel for kernel in kernels if is_stale(kernel, find_files_changed_since(base, plugin))]
    out.mkdir(parents=True, exist_ok=True)
    images = json.loads(Path("stack.json").read_text())[plugin.image]
    if isinstance(images, str):
        images = dict.fromkeys(Arch, images)
    # the images of a plugin differ in what they are for, not in the versions that compiled code depends on:
    # a kernel compiled in another version is not loaded, and fails its evaluation
    image = next(iter(images.values()))
    jobs: list[dict[str, Any]] = []
    lines = []
    evaluated: set[Path] = set()
    fail_fast = "--fail-fast" if labels is not None else ""

    def add_job(name: str, kernels: list[Path], tasks: list[str], arguments: str, **job: str) -> None:
        (out / f"kernels-{name}.txt").write_text("".join(f"{kernel}\n" for kernel in kernels))
        tools = sorted({tool for task in tasks for tool in TOOLS.get(task, ())})
        jobs.append({"name": name, "tasks": ",".join(tasks), "arguments": arguments, "tools": tools} | job)

    for arch, count in sorted(Counter(kernel.parent.name for kernel in kernels).items()):
        lines.append(f"- {arch}: {count} kernels")
        for machine in (known for known in RUNNERS if known.arch == arch):
            chosen = [
                kernel
                for kernel in kernels
                if kernel.parent.name == arch
                and (base is not None or kernel in paths or not is_up_to_date(kernel, machine))
            ]
            if labels is not None and EVAL_LABEL not in labels:
                lines.append(f"  - {machine}: not evaluated, add the label `{EVAL_LABEL}` to evaluate")
                continue
            lines.append(f"  - {machine}: {len(chosen)} evaluated")
            if chosen:
                evaluated.update(chosen)
                add_job(
                    machine,
                    chosen,
                    [task for task in TASKS if task not in PLACEMENTS and task not in LEFT_OUT],
                    f"--repeats 3 {fail_fast}",
                    runner=RUNNERS[machine],
                    image=images[arch],
                )
                comparisons = {str(kernel): compare(kernel, machine, base) for kernel in chosen}
                (out / f"comparisons-{machine}.json").write_text(json.dumps(comparisons) + "\n")
    for task, runner in PLACEMENTS.items() if evaluated else ():
        add_job(task, sorted(evaluated), [task], fail_fast, runner=runner, image=image)
        lines.append(f"- {task}: {len(evaluated)} kernels, on {runner}")
    builds = bool(jobs) or (
        base is not None and any(changes_wheel(file, plugin) for file in _names_changed_since(base))
    )
    lines = lines or ["None: no kernel's results are stale."]
    lines += ["", "The wheel is built." if builds else "No wheel is built: nothing it is built from changed."]
    write_page(f"{plugin.name} kernels to evaluate", "\n".join(lines), {})
    return {"plugin": plugin.name, "image": image, "jobs": json.dumps(jobs)} if builds else None


def _is_same(workload: Workload, other: Workload) -> bool:
    """Tell whether two workloads are of the same calls: the traces they are measured with do not count."""
    return all(workload[field] == other[field] for field in ("operator", "axes", "inputs"))


def _code_of(data: dict[str, Any]) -> Kernel:
    """Read what Kernel.code_hash is of from the JSON of a kernel's file, without its operator."""
    fields = {
        field: data[field] for field in ("operator", "arch", "language", "requires", "entry", "sources")
    }
    fields["compile_flags"] = tuple(data.get("compile_flags", ()))
    return Kernel(id="", description="", authors=(), workloads=(), **fields)


def _code_hash(data: dict[str, Any]) -> str:
    return _code_of(data).code_hash()


@functools.cache
def _find_code_hashes(directory: Path) -> frozenset[str]:
    return frozenset(_code_hash(json.loads(file.read_text())) for file in directory.glob("*.json"))


@functools.cache
def _names_changed_since(base: str) -> frozenset[str]:
    """List the files that differ at all between a commit and HEAD, a renamed one by both of its names."""
    return _git_names("diff", "--name-only", "--no-renames", base, "HEAD")


@functools.cache
def _files_at(commit: str, directory: Path) -> frozenset[str]:
    """List the files directly in a directory as it is at a commit."""
    return _git_names("ls-tree", "--name-only", commit, "--", f"{directory}/")


def _text_at(commit: str, file: Path) -> str | None:
    """Read a file as it is at a commit, None if it is not there."""
    if str(file) not in _files_at(commit, file.parent):
        return None
    return _git("show", f"{commit}:{file}") if str(file) in _names_changed_since(commit) else file.read_text()


def _git_names(*arguments: str) -> frozenset[str]:
    return frozenset(_git("-c", "core.quotepath=off", *arguments).splitlines())


def _git(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], check=True, capture_output=True, text=True).stdout


# ---- the rules of speed ----


@dataclass(frozen=True, kw_only=True)
class Comparison:
    """What a kernel is compared with on one machine, as compare finds it."""

    kernel: str  # the kernel's file
    existing: list[Workload]
    incumbents: list[dict[str, Any]]


@functools.cache
def read_comparisons(file: Path) -> dict[str, Comparison]:
    """Read a comparisons-<machine>.json, by kernel id."""
    return {
        Path(kernel).stem: Comparison(kernel=kernel, **comparison)
        for kernel, comparison in json.loads(file.read_text()).items()
    }


def compare_speed(result: WorkloadResult, comparison: Comparison) -> tuple[str, float]:
    """Name what a kernel has to beat on a workload, and give how many times as fast as that it is.

    It is the baseline, or the incumbent by its id, which is not timed again: the kernel's speedup over the
    baseline is divided by the one in the incumbent's results. A kernel that was not timed is 0 times as fast.
    """
    times = speedup(result) or 0
    for incumbent in comparison.incumbents:
        if incumbent["workload"] == result.workload:
            return Path(incumbent["kernel"]).stem, times / incumbent["speedup"]
    return "baseline", times


def is_fast_enough(result: WorkloadResult, comparison: Comparison) -> bool:
    """Tell whether a kernel that failed no task is fast enough on a workload to be in the repository."""
    versus, ratio = compare_speed(result, comparison)
    if result.workload in comparison.existing:
        return qualified(result) or ratio >= SOFT_MIN_SPEEDUP
    return qualified(result) and (versus == "baseline" or ratio >= MIN_SPEEDUP)


def why_too_slow(workloads: list[WorkloadResult], comparison: Comparison) -> str:
    """Say how near a kernel comes on the workload where it comes nearest to being fast enough."""
    nearest = []
    for result in workloads:
        if speedup(result) is not None:
            versus, ratio = compare_speed(result, comparison)
            needed = SOFT_MIN_SPEEDUP if result.workload in comparison.existing else MIN_SPEEDUP
            nearest.append((ratio / needed, f"at most {ratio:.3f}x {versus}, {needed}x is needed"))
    return max(nearest)[1] if nearest else "no workload was timed"


# ---- summarize, judge-speed, publish ----


def summarize(plugin: Plugin, job: str, plan_directory: Path, reports: Path) -> int:
    """Tell of the evaluation of one job, a line for each kernel that something is wrong with.

    The kernels' own reports have the rest: GitHub shows no page over 1 MiB. This runs where the wheel is
    installed. The exit code is 1 if a kernel failed a task, was compiled ahead but not evaluated so on a
    machine, or has no result and was not skipped.
    """
    log = (reports / "evaluate.log").read_text()
    skips = dict(SKIPPED.findall(log))
    loaded_ahead = set(LOADED_AHEAD.findall(log)) - set(NOT_LOADED_AHEAD.findall(log))
    kernels = (plan_directory / f"kernels-{job}.txt").read_text().splitlines()
    compared = plan_directory / f"comparisons-{job}.json"  # of a machine alone: elsewhere no kernel is timed
    comparisons = read_comparisons(compared) if compared.is_file() else {}
    ahead, passed = 0, 0
    failed, missing, slow, wrong_baselines, skipped = [], [], [], [], []
    unchecked: dict[str, list[str]] = {}  # by task
    for path in map(Path, kernels):
        kernel_id, comparison = path.stem, comparisons.get(path.stem)
        kernel, file = f"- `{path}`", reports / "results" / f"{kernel_id}.results.json"
        if not file.is_file():
            if kernel_id in skips:
                skipped.append(f"{kernel}: {skips[kernel_id]}")
            else:
                missing.append(kernel)
            continue
        results = json.loads(file.read_text())
        workloads, failures = as_workload_results(results), failed_tasks(results)
        if comparison and (AOT_DIR / artifact_path(_code_of(json.loads(path.read_text())))).is_dir():
            ahead += 1
            if kernel_id not in loaded_ahead:
                failures.append("compiled ahead, but not loaded from the wheel: evaluate.log tells why")
        if failures:
            more = f" (and {len(failures) - 1} more)" if len(failures) > 1 else ""
            failed.append(f"{kernel}: {' '.join(failures[0].split())[:500]}{more}")
        else:
            passed += 1
            if comparison and (count := sum(not is_fast_enough(each, comparison) for each in workloads)):
                slow.append(f"{kernel}: {count} of {len(workloads)} workloads")
        for task, reason in {task.task: task.reason for each in workloads for task in each.tasks}.items():
            if reason and "not checked: " in reason:
                unchecked.setdefault(task, []).append(f"{kernel}: {' '.join(reason.split())[:500]}")
        if count := sum(any(task.baseline_passed is False for task in result.tasks) for result in workloads):
            wrong_baselines.append(f"{kernel}: {count} of {len(workloads)} workloads")
    write_page(
        f"{plugin.name} kernels, {job}",
        f"{passed} passed, {len(failed)} failed, {len(skipped)} skipped, {len(missing)} without a result."
        + (f" {ahead} were compiled ahead, the others as they ran." if comparisons else ""),
        {
            "Failed": failed,
            "Without a result: the evaluation ended before them": missing,
            "Not fast enough on some workloads": slow,
            "The baseline is wrong or raised, to be looked into": wrong_baselines,
            "Skipped: the environment does not meet their requires": skipped,
        }
        | {f"Not checked by {task}, which fails no kernel": lines for task, lines in unchecked.items()},
    )
    return 1 if failed or missing else 0


def _read_evaluated(plan_directory: Path, directory: Path) -> Iterator[tuple[dict[str, Any], Comparison]]:
    """Read each kernel's results on each machine in a directory, and what the kernel is compared with.

    The results of the tasks of PLACEMENTS, which have no machine, are put into those of every machine.
    """
    read = [json.loads(file.read_text()) for file in sorted(directory.rglob("*.results.json"))]
    placed: dict[str, list[dict[str, Any]]] = {}  # by kernel
    for results in read:
        if not results["machine"]:
            placed.setdefault(results["kernel"], []).append(results)
    for results in filter(lambda results: results["machine"], read):
        for others in placed.get(results["kernel"], []):
            for workload, other in zip(results["results"], others["results"], strict=True):
                merged = workload["tasks"] + other["tasks"]
                workload["tasks"] = sorted(merged, key=lambda task: list(TASKS).index(task["task"]))
        comparisons = read_comparisons(plan_directory / f"comparisons-{results['machine']}.json")
        yield results, comparisons[results["kernel"]]


def judge_speed(plugin: Plugin, plan_directory: Path, directory: Path) -> int:
    """Tell which kernels are fast enough to be in the repository.

    One machine will do, and one workload there: the runtime goes by the results of the machine it runs on. A
    kernel is not judged on a machine if it failed a task: summarize fails for it. The exit code is 1 if a
    kernel is fast enough nowhere, or none is judged.
    """
    slow: dict[str, str] = {}  # each kernel judged: a line for each machine it is not fast enough on
    fast = set()
    for results, comparison in _read_evaluated(plan_directory, directory):
        if failed_tasks(results):
            continue
        workloads = as_workload_results(results)
        slow.setdefault(comparison.kernel, "")
        if any(is_fast_enough(result, comparison) for result in workloads):
            fast.add(comparison.kernel)
        else:
            slow[comparison.kernel] += f"\n  - {results['machine']}: {why_too_slow(workloads, comparison)}"
    nowhere = [f"- `{kernel}`{why}" for kernel, why in slow.items() if kernel not in fast]
    write_page(
        f"Are the {plugin.name} kernels fast enough",
        f"{len(fast)} are, on one machine at least. {len(nowhere)} are on none.",
        {
            "Fast enough on no machine": nowhere,
            "Fast enough, but not on these machines": [
                f"- `{kernel}`{why}" for kernel, why in slow.items() if kernel in fast and why
            ],
        },
    )
    return 1 if nowhere or not fast else 0


def publish(plugin: Plugin, plan_directory: Path, directory: Path, measured_at: str) -> int:
    """Write the results where the runtime reads them, in a checkout of the branch they are for.

    Those of a kernel that failed a task, or is not fast enough, on their machine are not written, and the
    ones from before are removed, for the runtime not to go by them. Those that a change of the branch since
    they were measured, at the commit measured_at, makes stale are dropped, and those without the result of a
    task of PLACEMENTS.
    """
    changed = find_files_changed_since(measured_at, plugin)
    published: Counter[str] = Counter()
    dropped, unfit, unfinished = [], [], []
    for results, comparison in _read_evaluated(plan_directory, directory):
        kernel, machine = Path(comparison.kernel), results["machine"]
        target, failures = results_file(kernel, machine), failed_tasks(results)
        ran = {task["task"] for result in results["results"] for task in result["tasks"]}
        if not kernel.is_file() or is_stale(kernel, changed):
            dropped.append(f"- `{kernel}` on {machine}")
        elif not failures and not PLACEMENTS.keys() <= ran:
            unfinished.append(f"- `{kernel}` on {machine}")
        elif not failures and any(
            is_fast_enough(result, comparison) for result in as_workload_results(results)
        ):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(dump_results(results) + "\n")
            published[machine] += 1
        else:
            unfit.append(f"- `{kernel}` on {machine}")
            target.unlink(missing_ok=True)
    write_page(
        f"{plugin.name} results published",
        "\n".join(f"- {machine}: {count} kernels" for machine, count in sorted(published.items())) or "None.",
        {
            "Not published: wrong, or not fast enough, on that machine": unfit,
            "Dropped: the branch changed them since they were measured": dropped,
            f"Dropped: not every one of {', '.join(PLACEMENTS)} came to them": unfinished,
        },
    )
    return 0


def main() -> int:
    """Run the command given on the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("plan")
    command.set_defaults(run=plan)
    command.add_argument("--out", type=Path, required=True, help="the directory to write the plan into")
    command.add_argument("--base", help="evaluate only what the changes since this commit make stale")
    command.add_argument("--labels", type=json.loads, help="the pull request's labels, a JSON list")
    everything = [plugin.directory for plugin in PLUGINS.values()]
    command.add_argument("paths", type=Path, nargs="*", default=everything, help="kernels, or directories")

    arguments: dict[Callable[..., int], dict[str, Callable[[str], Any]]] = {
        summarize: {"job": str, "plan_directory": Path, "reports": Path},
        judge_speed: {"plan_directory": Path, "directory": Path},
        publish: {"plan_directory": Path, "directory": Path, "measured_at": str},
    }
    for run, types in arguments.items():
        command = commands.add_parser(run.__name__.replace("_", "-"), description=run.__doc__)
        command.set_defaults(run=run)
        command.add_argument("plugin", type=PLUGINS.__getitem__)
        for name, convert in types.items():
            command.add_argument(name, type=convert)

    given = vars(parser.parse_args())
    return given.pop("run")(**given)


if __name__ == "__main__":
    sys.exit(main())
