# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""evaluate: kernels of the made-up operators put through the tasks, what is refused before any is tested,
and what the runtime then uses.
"""

import inspect
import json
from pathlib import Path

import pytest
import torch

from aklr.__main__ import main
from aklr.core.kernel import Kernel, KernelResults, TaskResult, qualified
from aklr.core.operator import Operator
from aklr.core.runtime import select
from aklr.evaluation.report import write_results
from aklr.evaluation.runner import evaluate, evaluate_kernel, kernel_files
from aklr.evaluation.tasks import TASKS
from tests.fake_op.kernels import (
    DIST_SOURCE,
    HEAD,
    another_arch,
    asm_kernel_file,
    call,
    dist_workload,
    hip_kernel_file,
    kernel_file,
    workload,
    write,
)
from tests.machine import in_processes, needs_asm, needs_gpu, needs_gpus, needs_hip

ROWS = 2**20  # 32 MB an input: a timing rotates through 16 copies of them, not through millions
STATIC = [TASKS["static_check"]]  # needs no GPU


def directory(operator: type[Operator]) -> Path:
    return Path(inspect.getfile(operator)).parent


@needs_gpu
def test_kernels_go_through_the_tasks_and_the_runtime_uses_the_one_that_qualifies(operator):
    write(operator, "000000b1", kernel_file([workload(ROWS)]), results=None)
    write(operator, "000000b2", kernel_file([workload(ROWS)], HEAD + "    return a - b\n"), results=None)
    write(operator, "000000b3", kernel_file([workload(ROWS)]) | {"arch": another_arch()}, results=None)

    paths = kernel_files([directory(operator)], device_arch=None)  # the three, in their archs' directories
    devices = [torch.cuda.current_device()]
    right, wrong = evaluate(paths, list(TASKS.values()), devices, seed=0, repeats=1)  # not the other arch's
    assert [task.task for task in right.results[0].tasks] == list(TASKS)  # every task, in their order
    assert qualified(right.results[0])
    assert [task.task for task in wrong.results[0].tasks] == ["static_check", "correctness"]  # and no further
    assert not qualified(wrong.results[0])

    for results in (right, wrong):
        write_results(results, directory(operator) / "results" / results.arch / results.machine)
    written = directory(operator) / "results" / right.arch / right.machine / "000000b1.results.json"
    assert KernelResults.from_json(operator, json.loads(written.read_text())) == right
    a, b = call(ROWS)
    choice = select(operator, (a, b), {})
    assert choice.kernel.id == "000000b1"
    assert torch.equal(choice.run(a, b), a + b)


@needs_gpu
@needs_hip
def test_a_hip_kernel_goes_through_the_tasks_and_the_runtime_uses_it(operator):
    write(operator, "000000b1", hip_kernel_file([workload(ROWS)]), results=None)
    paths = kernel_files([directory(operator)], device_arch=None)
    devices = [torch.cuda.current_device()]
    (results,) = evaluate(paths, list(TASKS.values()), devices, seed=0, repeats=1)
    assert [task.task for task in results.results[0].tasks] == list(TASKS)
    assert qualified(results.results[0])

    write_results(results, directory(operator) / "results" / results.arch / results.machine)
    a, b = call(ROWS)
    choice = select(operator, (a, b), {})
    assert choice.kernel.id == "000000b1"
    assert torch.equal(choice.run(a, b, negate=True), -(a + b))


@needs_gpu
@needs_asm
def test_an_asm_kernel_goes_through_the_tasks_and_the_runtime_uses_it(operator):
    write(operator, "000000b1", asm_kernel_file([workload(ROWS)]), results=None)
    paths = kernel_files([directory(operator)], device_arch=None)
    devices = [torch.cuda.current_device()]
    (results,) = evaluate(paths, list(TASKS.values()), devices, seed=0, repeats=1)
    assert [task.task for task in results.results[0].tasks] == list(TASKS)
    assert qualified(results.results[0])

    write_results(results, directory(operator) / "results" / results.arch / results.machine)
    a, b = call(ROWS)
    choice = select(operator, (a, b), {})
    assert choice.kernel.id == "000000b1"
    assert torch.equal(choice.run(a, b, negate=True), -(a + b))


def test_static_check_alone_needs_no_gpu_and_leaves_no_kernel_out(operator):
    write(operator, "000000b1", kernel_file([workload(4)]) | {"arch": another_arch()}, results=None)
    path = directory(operator) / "impls" / another_arch() / "000000b1.json"
    (results,) = evaluate([path], STATIC, devices=[], seed=0, repeats=1)
    assert results.results[0].tasks[0].passed
    assert (results.arch, results.machine) == (another_arch(), "")


@pytest.mark.parametrize(
    ("arguments", "evaluated"),
    [([], ["000000b1", "000000b2", "000000b3"]), (["--fail-fast"], ["000000b1", "000000b2"])],
)
def test_fail_fast_evaluates_no_kernel_after_one_that_failed(
    operator, tmp_path, monkeypatch, arguments, evaluated
):
    for kernel_id, source in (
        ("b1", ""),
        ("b2", "import aiter\n"),
        ("b3", ""),
    ):  # static_check takes no import of it
        kernel = kernel_file([workload(4)], source + HEAD + "    return a + b\n") | {"arch": another_arch()}
        write(operator, f"000000{kernel_id}", kernel, results=None)
    given = ["--tasks", "static_check", "--kernels", str(directory(operator)), "--out", str(tmp_path)]
    monkeypatch.setattr("sys.argv", ["aklr", "evaluate", *given, *arguments])
    assert main() == 0  # what follows from a failure is not the evaluation's to say
    assert sorted(file.name.split(".")[0] for file in tmp_path.glob("*.results.json")) == evaluated


def test_the_results_have_the_hashes_of_what_they_hang_on(operator):
    kernel = kernel_file([workload((1, 4))])
    write(operator, "000000b1", kernel, results=None)
    (directory(operator) / "traces").mkdir()
    (directory(operator) / "traces" / "m.json").write_text('[{"m": 2}]')
    path = directory(operator) / "impls" / kernel["arch"] / "000000b1.json"
    (results,) = evaluate([path], STATIC, devices=[], seed=0, repeats=1)
    code = {
        "kernel": Kernel.from_json("000000b1", operator, kernel),
        "operator": operator,
        "reference": operator.reference,
        "baseline": operator.baseline,
        "initializer": operator.initializer,
    }
    hashes = {name: part.code_hash() for name, part in code.items()}
    assert results.hashes == hashes | {"traces": results.hashes["traces"]}
    assert list(results.hashes["traces"]) == ["traces/m.json"]


def test_a_directory_stands_for_the_kernel_files_under_it(operator):
    kernel = kernel_file([workload(4)])
    write(operator, "000000b1", kernel, results=None)
    (directory(operator) / "traces").mkdir()
    (directory(operator) / "traces" / "m.json").write_text("{}")  # no kernel file, as a results file is none
    file = directory(operator) / "impls" / kernel["arch"] / "000000b1.json"
    assert kernel_files([directory(operator)], device_arch=None) == [file]
    assert kernel_files([directory(operator) / "impls", file], device_arch=None) == [file, file]


def test_a_kernel_file_outside_an_operators_directory_is_refused(tmp_path):
    kernel = kernel_file([workload(4)])
    path = tmp_path / "impls" / kernel["arch"] / "000000b1.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(kernel))
    with pytest.raises(ValueError, match=r"operator\.py"):
        list(evaluate([path], STATIC, devices=[], seed=0, repeats=1))


def test_a_kernel_file_in_another_archs_directory_is_refused(operator):
    kernel = kernel_file([workload(4)])
    write(operator, "000000b1", kernel, results=None)
    path = directory(operator) / "impls" / kernel["arch"] / "000000b1.json"
    path.write_text(json.dumps(kernel | {"arch": "gfx999"}))
    with pytest.raises(ValueError, match="gfx999"):
        list(evaluate([path], STATIC, devices=[], seed=0, repeats=1))


def test_an_operator_whose_reference_compares_other_than_its_mutable_tensors_is_refused(
    operator, monkeypatch
):
    write(operator, "000000b1", kernel_file([workload(4)]), results=None)
    monkeypatch.setattr(operator.reference, "criteria", {})
    with pytest.raises(ValueError, match="criteria compare"):
        list(evaluate(kernel_files([directory(operator)], None), STATIC, devices=[], seed=0, repeats=1))


@needs_gpus(4)
def test_each_workload_runs_on_as_many_gpus_as_its_ranks_and_passes_where_every_rank_does(dist_operator):
    workloads = [dist_workload(2), dist_workload(4), dist_workload(2, m=8)]

    def correctness(source: str) -> list[TaskResult]:
        kernel = Kernel.from_json("000000e1", dist_operator, kernel_file(workloads, source))
        results = evaluate_kernel(kernel, dist_operator, [TASKS["correctness"]], [0, 1, 2, 3], seeds=[0])
        return [result.tasks[0] for result in results]

    right = correctness(DIST_SOURCE)
    # right, were every rank's x the same
    alone = correctness(DIST_SOURCE.replace("dist.all_reduce(y)", "y *= dist.get_world_size()"))
    assert [result.passed for result in right] == [True, True, True]
    assert all(result.baseline_passed for result in right)
    assert [result.passed for result in alone] == [False, False, False]
    assert "rank 0: " in alone[1].reason and "rank 3: " in alone[1].reason


@needs_gpu
def test_devices_too_few_for_a_kernel_are_refused_before_any_is_tested(dist_operator):
    write(dist_operator, "000000e1", kernel_file([dist_workload(4)], DIST_SOURCE), results=None)
    paths = kernel_files([directory(dist_operator)], device_arch=None)
    with pytest.raises(ValueError, match="takes 4 devices at once, 1 are given"):
        list(evaluate(paths, [TASKS["correctness"]], [torch.cuda.current_device()], seed=0, repeats=1))


@needs_gpus(2)
def test_kernels_of_one_gpu_go_first_and_those_of_several_after(operator, dist_operator):
    write(dist_operator, "000000e1", kernel_file([dist_workload(2)], DIST_SOURCE), results=None)
    write(operator, "000000e2", kernel_file([workload(4)]), results=None)
    paths = kernel_files([directory(dist_operator), directory(operator)], device_arch=None)
    evaluated = list(evaluate(paths, [TASKS["correctness"]], [0, 1], seed=0, repeats=1))
    assert [results.kernel for results in evaluated] == ["000000e2", "000000e1"]
    assert all(results.results[0].tasks[0].passed for results in evaluated)


def served(operator: type[Operator]) -> tuple[str, bool] | None:
    """In a rank: the kernel the runtime picks for a call of ROWS rows, and whether it is right there."""
    operator.reference.setup()
    x = torch.randn(ROWS, 8, device="cuda")
    choice = select(operator, (x,), {})
    if choice is None:
        return None
    return choice.kernel.id, torch.allclose(choice.run(x), operator.reference().run(x))


@needs_gpus(3)
def test_a_kernel_of_several_gpus_goes_through_every_task_and_the_runtime_uses_it_in_a_group_of_its_ranks(
    dist_operator,
):
    write(dist_operator, "000000e1", kernel_file([dist_workload(2, m=ROWS)], DIST_SOURCE), results=None)
    paths = kernel_files([directory(dist_operator)], device_arch=None)
    (results,) = evaluate(paths, list(TASKS.values()), [0, 1], seed=0, repeats=1)
    (result,) = results.results
    assert [task.task for task in result.tasks] == list(TASKS)  # every task, in their order
    assert qualified(result)  # the baseline does 3 times the work

    write_results(results, directory(dist_operator) / "results" / results.arch / results.machine)
    assert in_processes(served, dist_operator, [0, 1]) == [("000000e1", True)] * 2
    assert in_processes(served, dist_operator, [0, 1, 2]) == [None] * 3  # no workload of 3 ranks
