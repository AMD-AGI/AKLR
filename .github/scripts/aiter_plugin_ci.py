# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What CI does around an evaluation of aklr/plugins/aiter's kernels. docs/ci.md, section 5, tells the rules.

plan: choose the kernels to evaluate, and the machines.
summarize: tell a reviewer of the evaluation on one machine. Fail if a kernel is wrong.
judge-speed: fail if a kernel is fast enough on no machine.
publish: put the results where the runtime reads them.

Each writes a page to stdout, as Markdown, and tells its arguments with --help.
"""

import argparse
import functools
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from failed_tasks import failed_tasks

from aklr.core.kernel import Kernel, TaskResult, WorkloadResult, qualified, speedup
from aklr.core.kernel.result import MIN_SPEEDUP
from aklr.core.operator.utils import hash_code
from aklr.core.platform.device import Machine
from aklr.evaluation.runner import hashes_of, read_kernel

PLUGIN = Path("aklr/plugins/aiter")
# the label of the runner of each machine CI has. scripts/setup_ci_runner.sh sets one up
RUNNERS = {Machine.MI300X: "aklr-gpu-mi300x", Machine.MI355X: "aklr-gpu-mi355x"}
EVAL_LABEL = "ci:eval"
DEFINITION = ("operator.py", "reference.py", "baseline.py", "initializer.py")
SOFT_MIN_SPEEDUP = 1.03  # for an existing workload, less than MIN_SPEEDUP because timings vary
RETAIN_MIN_SPEEDUP = 0.99  # an existing workload below it has regressed
# how aklr/evaluation/runner.py says that this environment cannot test a kernel
SKIPPED = re.compile(r"(\w+) is not tested: (.+)")

Workload = dict[str, Any]  # as a kernel's file has it


def write_page(title: str, text: str, sections: dict[str, list[str]]) -> None:
    """Write a page to stdout: a text, then the sections that have entries."""
    lines = [f"### {title}", "", text, ""]
    for name, entries in sections.items():
        if entries:
            lines += [f"**{name}**", "", *entries, ""]
    sys.stdout.write("\n".join(lines))


# ---- plan ----


def find_kernel_files(paths: list[Path]) -> list[Path]:
    """List the kernel files that paths, given from the repository's root, are or hold.

    Raises:
        ValueError: A path is not in aklr/plugins/aiter, or holds no kernel.
    """
    found: set[Path] = set()
    for path in paths:
        if ".." in path.parts or not path.is_relative_to(PLUGIN):
            raise ValueError(f"{path} is not under {PLUGIN}: give paths from the repository's root")
        files = [path] if path.is_file() else path.rglob("*.json")
        kernels = {file for file in files if file.suffix == ".json" and file.parent.parent.name == "impls"}
        if not kernels:
            raise ValueError(f"{path} holds no kernel, which is a file impls/<arch>/<id>.json")
        found |= kernels
    return sorted(found)


@functools.cache
def find_files_changed_since(base: str) -> frozenset[str]:
    """List the files that differ from a commit to HEAD in what results depend on."""
    return frozenset(name for name in _names_changed_since(base) if _differs(Path(name), base))


def _differs(file: Path, base: str) -> bool:
    if file.suffix != ".py" and file.name != "stack.json" and file.parent.parent.name != "impls":
        return True
    before, now = _text_at(base, file), _text_at("HEAD", file)
    return before is None or now is None or _content(file, before) != _content(file, now)


def _content(file: Path, text: str) -> Any:
    """Take from a file what results depend on: no comments, and no description of a kernel."""
    if file.suffix == ".py":
        return hash_code(text)
    if file.name == "stack.json":
        data = json.loads(text)
        return data["aiter"], data["aiter_image"]
    data = read_kernel_at(text)
    return data["operator"], _code_hash(data), data["workloads"]


def read_kernel_at(text: str) -> dict[str, Any]:
    """Read the JSON of a kernel's file as it is at a commit: one from before there was env has none."""
    return {"env": {}} | json.loads(text)


def is_stale(kernel: Path, changed: frozenset[str]) -> bool:
    """Tell whether the changed files make a kernel's results stale."""
    if "stack.json" in changed or any(
        file.startswith(("aklr/core/", "aklr/evaluation/")) and not file.endswith(".md") for file in changed
    ):
        return True
    workloads = json.loads(kernel.read_text())["workloads"]
    traces = {trace for workload in workloads for trace in workload.get("traces", [])}
    depends_on = {str(kernel), *(str(kernel.parents[2] / name) for name in (*DEFINITION, *traces))}
    return not depends_on.isdisjoint(changed)


def is_up_to_date(kernel: Path, machine: Machine) -> bool:
    """Tell whether the repository has a kernel's results on a machine, for each workload and the code of now.

    A change to aklr/core, aklr/evaluation or stack.json is not found: the results have no hash of them.
    """
    file = results_file(kernel, machine)
    if not file.is_file():
        return False
    results = json.loads(file.read_text())
    measured = [result["workload"] for result in results["results"]]
    workloads = json.loads(kernel.read_text())["workloads"]
    return results["hashes"] == hashes_of(*read_kernel(kernel)) and all(map(measured.__contains__, workloads))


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
        data = read_kernel_at(_text_at(commit, Path(file)))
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
            # under another env, speedups are over another baseline
            if other["operator"] != data["operator"] or other["env"] != data["env"]:
                continue
            if other["code_hash"] == own:
                before += other["workloads"]
            elif other["code_hash"] in kept:
                rivals += [(times, other["file"], workload) for workload, times in other["speedups"]]
    existing, incumbents = [], []
    for workload in data["workloads"]:
        if any(_is_same(workload, other) for other in before):
            existing.append(workload)
        elif found := [(times, file) for times, file, other in rivals if _is_same(workload, other)]:
            times, file = max(found)
            incumbents.append({"workload": workload, "kernel": file, "speedup": times})
    return {"existing": existing, "incumbents": incumbents}


def plan(paths: list[Path], out: Path, base: str | None, labels: list[str] | None) -> int:
    """Write which kernels to evaluate into the directory out. Each is evaluated on every machine of its arch.

    kernels-<machine>.txt: the kernels to evaluate on a machine, one a line.
    comparisons-<machine>.json: what compare finds of each.
    jobs.json: the evaluations to run, each its machine, runner and image. A pull request has none without the
        label ci:eval.

    With a base, they are the kernels whose results the changes since that commit make stale, not those that a
    change before did. Without one, they are the kernels given by their own files, and of those in a directory
    the ones not up to date.
    """
    kernels = find_kernel_files(paths)
    if base is not None:
        kernels = [kernel for kernel in kernels if is_stale(kernel, find_files_changed_since(base))]
    out.mkdir(parents=True, exist_ok=True)
    images = json.loads(Path("stack.json").read_text())["aiter_image"]
    jobs, lines = [], []
    for arch in sorted({kernel.parent.name for kernel in kernels}):
        of_arch = [kernel for kernel in kernels if kernel.parent.name == arch]
        lines.append(f"- {arch}: {len(of_arch)} kernels")
        for machine in (known for known in Machine if known.arch == arch):
            if machine not in RUNNERS:
                state = "not evaluated, CI has no such machine"
            elif labels is not None and EVAL_LABEL not in labels:
                state = f"not evaluated, add the label `{EVAL_LABEL}` to evaluate"
            elif chosen := [
                kernel
                for kernel in of_arch
                if base is not None or kernel in paths or not is_up_to_date(kernel, machine)
            ]:
                state = f"{len(chosen)} evaluated on `{RUNNERS[machine]}`"
                jobs.append({"machine": machine, "runner": RUNNERS[machine], "image": images[arch]})
                (out / f"kernels-{machine}.txt").write_text("".join(f"{kernel}\n" for kernel in chosen))
                comparisons = {str(kernel): compare(kernel, machine, base) for kernel in chosen}
                (out / f"comparisons-{machine}.json").write_text(json.dumps(comparisons) + "\n")
            else:
                state = "not evaluated, all results are up to date"
            lines.append(f"  - {machine}: {state}")
    (out / "jobs.json").write_text(json.dumps(jobs) + "\n")
    write_page("aiter kernels to evaluate", "\n".join(lines) or "None: no kernel's results are stale.", {})
    return 0


def _is_same(workload: Workload, other: Workload) -> bool:
    """Tell whether two workloads are of the same calls: the traces they are measured with do not count."""
    return all(workload[field] == other[field] for field in ("operator", "axes", "inputs"))


def _code_hash(data: dict[str, Any]) -> str:
    """Work out Kernel.code_hash from the JSON of a kernel's file, without its operator."""
    names = ("operator", "arch", "language", "requires", "entry", "sources", "env")
    fields = {field: data[field] for field in names}
    fields["compile_flags"] = tuple(data.get("compile_flags", ()))
    return Kernel(id="", description="", authors=(), workloads=(), **fields).code_hash()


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


def verdict_of(result: WorkloadResult, comparison: Comparison) -> str:
    """Name what is found of a kernel on a workload: "passed", or what is wrong."""
    failed = next((task.task for task in result.tasks if task.passed is False), None)
    if failed is not None:
        return f"{failed}_failed"
    times = speedup(result)
    if times is None:
        return "not_measured"
    if result.workload in comparison.existing:
        return "passed" if qualified(result) or times >= RETAIN_MIN_SPEEDUP else "regressed"
    return "passed" if is_fast_enough(result, comparison) else "not_faster"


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


def describe(workload: Workload, others: list[WorkloadResult]) -> str:
    """Write a workload: its axes, and the inputs that are not the same in all of the kernel's workloads."""
    values = workload["axes"] | {
        name: value
        for name, value in workload["inputs"].items()
        if any(other.workload["inputs"].get(name) != value for other in others)
    }
    return " ".join(f"{name}={_describe_value(value)}" for name, value in values.items())


def _describe_value(value: dict[str, Any]) -> str:
    ((kind, content),) = value.items()
    if kind == "range":
        return f"{content[0]}..{content[1]}"
    if kind == "tensor":
        return content["dtype"] if content else "none"
    return str(content)


def _on_one_line(reason: str) -> str:
    return " ".join(reason.split())[:500]


def summarize(machine: str, comparisons: Path, directory: Path, log: Path) -> int:
    """Tell of the evaluation on one machine, a row for each workload, as the CI of main does.

    A workload that a kernel is not fast enough on is demoted: the kernel's other workloads stand. The exit
    code is 1 if a kernel failed a task, or has no result and was not skipped.
    """
    reasons = dict(SKIPPED.findall(log.read_text()))
    passed, rows = 0, []
    failed, demoted, wrong_baselines, skipped, missing = [], [], [], [], []
    for kernel_id, comparison in read_comparisons(comparisons).items():
        kernel, file = comparison.kernel, directory / f"{kernel_id}.results.json"
        if not file.is_file():
            if kernel_id in reasons:
                skipped.append(f"- `{kernel}`: {reasons[kernel_id]}")
            else:
                missing.append(f"- `{kernel}`")
            continue
        results = json.loads(file.read_text())
        workloads = as_workload_results(results)
        failures = failed_tasks(results)
        if failures:
            failed.append("\n  - ".join([f"- `{kernel}`", *map(_on_one_line, failures)]))
        else:
            passed += 1
        name = f"{Path(kernel).parents[2].name}/{kernel_id}"
        for result in workloads:
            workload, verdict = describe(result.workload, workloads), verdict_of(result, comparison)
            if verdict != "passed" and not failures:
                why = "; ".join(task.reason for task in result.tasks if task.reason)
                demoted.append(f"- `{name}` {workload}: {verdict}{why and f': {_on_one_line(why)}'}")
                verdict += " (demoted)"
            rows.append(f"| {name} | {workload} | {verdict} | {_describe_speed(result, comparison)} |")
        wrong = sum(any(task.baseline_passed is False for task in result.tasks) for result in workloads)
        if wrong:
            wrong_baselines.append(f"- `{kernel}`: on {wrong} of {len(workloads)} workloads")
    write_page(
        f"aiter kernels on {machine}",
        f"{passed} passed, {len(failed)} failed, {len(skipped)} skipped, {len(missing)} without a result."
        f" They have {len(rows)} workloads, {len(demoted)} of them are demoted.",
        {
            "Failed": failed,
            "Without a result: the evaluation ended before them": missing,
            "Workloads": rows
            and [
                "| kernel | workload | verdict | versus | ratio | speedup | kernel ms | baseline ms |",
                "|---|---|---|---|---|---|---|---|",
                *rows,
            ],
            "Demoted: not fast enough on that workload": demoted,
            "The baseline is wrong or raised, to be looked into": wrong_baselines,
            "Skipped: the environment does not meet their requires": skipped,
        },
    )
    return 1 if failed or missing else 0


def _describe_speed(result: WorkloadResult, comparison: Comparison) -> str:
    """Write the cells of a row from versus on."""
    times, performance = speedup(result), result.task("performance")
    if times is None or performance is None:
        return "- | - | - | - | -"
    versus, ratio = compare_speed(result, comparison)
    ms = performance.metrics
    return f"{versus} | {ratio:.3f} | {times:.3f} | {ms['kernel_ms']:.4g} | {ms['baseline_ms']:.4g}"


def judge_speed(plan_directory: Path, directory: Path) -> int:
    """Tell which kernels are fast enough to be in the repository.

    One machine will do, and one workload there: the runtime goes by the results of the machine it runs on. A
    kernel is not judged on a machine where it failed a task: summarize fails for it. The exit code is 1 if a
    kernel is fast enough nowhere, or none is judged.
    """
    slow: dict[str, str] = {}  # each kernel judged: a line for each machine it is not fast enough on
    fast, used = set(), set()  # the kernels fast enough on a machine, and those the runtime uses there
    for file in sorted(directory.rglob("*.results.json")):
        results = json.loads(file.read_text())
        if failed_tasks(results):
            continue
        comparison = _read_comparison(plan_directory, results)
        kernel, workloads = comparison.kernel, as_workload_results(results)
        enough = [result for result in workloads if is_fast_enough(result, comparison)]
        slow.setdefault(kernel, "")
        if enough:
            fast.add(kernel)
        else:
            slow[kernel] += f"\n  - {results['machine']}: {why_too_slow(workloads, comparison)}"
        if any(map(qualified, enough)):
            used.add(kernel)
    nowhere = [f"- `{kernel}`{why}" for kernel, why in slow.items() if kernel not in fast]
    write_page(
        "Are the aiter kernels fast enough",
        f"{len(fast)} are, on one machine at least. {len(nowhere)} are on none.",
        {
            "Fast enough on no machine": nowhere,
            "Fast enough, but not on these machines": [
                f"- `{kernel}`{why}" for kernel, why in slow.items() if kernel in fast and why
            ],
            f"Passed by {SOFT_MIN_SPEEDUP}x on existing workloads: the runtime takes {MIN_SPEEDUP}x": [
                f"- `{kernel}`" for kernel in slow if kernel in fast - used
            ],
        },
    )
    return 1 if nowhere or not fast else 0


def publish(plan_directory: Path, directory: Path, measured_at: str) -> int:
    """Copy the results to where the runtime reads them, in a checkout of the branch they are for.

    Those of a kernel that failed a task, or is not fast enough, on their machine are not copied, and the ones
    from before are removed, for the runtime not to go by them. Those that a change of the branch since they
    were measured makes stale are dropped.
    """
    kernels = {(kernel.parent.name, kernel.stem): kernel for kernel in find_kernel_files([PLUGIN])}
    published: Counter[str] = Counter()
    dropped, unfit = [], []
    for file in sorted(directory.rglob("*.results.json")):
        results = json.loads(file.read_text())
        machine = results["machine"]
        kernel = kernels.get((results["arch"], results["kernel"]))
        if kernel is None or is_stale(kernel, find_files_changed_since(measured_at)):
            dropped.append(f"- `{results['kernel']}` on {machine}")
            continue
        target, comparison = results_file(kernel, machine), _read_comparison(plan_directory, results)
        if failed_tasks(results) or not any(
            is_fast_enough(result, comparison) for result in as_workload_results(results)
        ):
            removed = ". Its results from before are removed" if target.exists() else ""
            unfit.append(f"- `{kernel}` on {machine}{removed}")
            target.unlink(missing_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, target)
        published[machine] += 1
    write_page(
        "Results published",
        "\n".join(f"- {machine}: {count} kernels" for machine, count in sorted(published.items())) or "None.",
        {
            "Not published: wrong, or not fast enough, on that machine": unfit,
            "Dropped: the branch changed them since they were measured": dropped,
        },
    )
    return 0


def _read_comparison(plan_directory: Path, results: dict[str, Any]) -> Comparison:
    """Read what the kernel that results are of is compared with on their machine."""
    return read_comparisons(plan_directory / f"comparisons-{results['machine']}.json")[results["kernel"]]


def main() -> int:
    """Run the command given on the command line."""
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser("plan", help="choose the kernels to evaluate, and the machines")
    command.set_defaults(run=plan)
    command.add_argument("--out", type=Path, required=True, help="the directory to write the plan into")
    command.add_argument("--base", help="evaluate only what the changes since this commit make stale")
    command.add_argument("--labels", type=json.loads, help="the pull request's labels, a JSON list")
    command.add_argument("paths", type=Path, nargs="+", help="kernel files, or directories of them")

    command = commands.add_parser("summarize", help="tell of the evaluation on one machine")
    command.set_defaults(run=summarize)
    command.add_argument("machine", help="the GPU model the kernels were evaluated on")
    command.add_argument("comparisons", type=Path, help="comparisons-<machine>.json of the plan")
    command.add_argument("directory", type=Path, help="holds the <id>.results.json files")
    command.add_argument("log", type=Path, help="what the evaluation printed")

    command = commands.add_parser("judge-speed", help="fail if a kernel is fast enough on no machine")
    command.set_defaults(run=judge_speed)
    command.add_argument("plan_directory", type=Path, help="where the plan was written")
    command.add_argument("directory", type=Path, help="holds the <id>.results.json files, at any depth")

    command = commands.add_parser("publish", help="put the results where the runtime reads them")
    command.set_defaults(run=publish)
    command.add_argument("plan_directory", type=Path, help="where the plan was written")
    command.add_argument("directory", type=Path, help="holds the <id>.results.json files, at any depth")
    command.add_argument("measured_at", help="the commit the results were measured at")

    arguments = vars(parser.parse_args())
    del arguments["command"]
    return arguments.pop("run")(**arguments)


if __name__ == "__main__":
    sys.exit(main())
