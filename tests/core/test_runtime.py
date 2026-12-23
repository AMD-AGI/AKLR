# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""select and dispatcher: which kernel a call is given, of those in the operator's directory."""

import inspect
import json
from collections import OrderedDict
from pathlib import Path

import pytest
import torch

from aklr.core.kernel.result import REQUIRED_TASKS
from aklr.core.operator import Operator
from aklr.core.runtime import custom_ops_in_compiled_code, dispatch, dispatcher, select
from tests.fake_op.kernels import (
    add,
    another_arch,
    another_machine,
    call,
    kernel_file,
    results_file,
    this_machine,
    workload,
    write,
)
from tests.machine import needs_gpu

pytestmark = needs_gpu  # a kernel is picked for a call on a GPU


def picked(operator: type[Operator], *args: object, **kwargs: object) -> str | None:
    """The id of the kernel select gives the call, None if it gives none."""
    choice = select(operator, args, kwargs)
    return None if choice is None else choice.kernel.id


def test_a_call_is_given_the_kernel_of_a_workload_containing_it(operator):
    add(operator, "000000a1", [workload(4)], speedups=[2.0])
    a, b = call(4)
    choice = select(operator, (a, b), {})
    assert choice.kernel.id == "000000a1"
    assert torch.equal(choice.run(a, b), a + b)


def test_no_kernel_where_no_workload_contains_the_call(operator):
    add(operator, "000000a1", [workload(4)], speedups=[2.0])
    assert picked(operator, *call(5)) is None  # another size
    assert picked(operator, *call(4), negate=True) is None  # another value of a scalar the workload writes


def test_a_range_contains_the_sizes_from_its_first_to_its_last(operator):
    add(operator, "000000a1", [workload((2, 16))], speedups=[2.0])
    assert [picked(operator, *call(m)) for m in (1, 2, 16, 17)] == [None, "000000a1", "000000a1", None]


def test_of_several_kernels_the_fastest(operator):
    add(operator, "000000a1", [workload(4)], speedups=[1.5])
    add(operator, "000000a2", [workload(4)], speedups=[3.0])
    add(operator, "000000a3", [workload(4)], speedups=[2.0])
    assert picked(operator, *call(4)) == "000000a2"


def test_a_workload_fixed_in_full_goes_before_a_faster_range(operator):
    add(operator, "000000a1", [workload(4)], speedups=[1.5])
    add(operator, "000000a2", [workload((1, 16))], speedups=[3.0])
    assert picked(operator, *call(4)) == "000000a1"
    assert picked(operator, *call(5)) == "000000a2"


def test_a_kernel_is_used_only_on_the_workloads_it_is_qualified_on(operator):
    add(operator, "000000a1", [workload(4), workload(5)], speedups=[2.0, 1.04])  # 1.05 qualifies
    assert picked(operator, *call(4)) == "000000a1"
    assert picked(operator, *call(5)) is None


def test_where_the_baseline_is_wrong_a_slower_kernel_is_used_and_of_several_the_fastest(operator):
    for kernel_id, times in (("000000a1", 0.5), ("000000a2", 0.8)):
        kernel = kernel_file([workload(4), workload(5)])
        results = results_file(operator, kernel_id, kernel, speedups=[times, times])
        correctness = next(t for t in results["results"][0]["tasks"] if t["task"] == "correctness")
        correctness["baseline_passed"] = False  # wrong on 4 rows, right on 5
        write(operator, kernel_id, kernel, results)
    assert picked(operator, *call(4)) == "000000a2"
    assert picked(operator, *call(5)) is None


@pytest.mark.parametrize("task", REQUIRED_TASKS)
@pytest.mark.parametrize("outcome", ["failed", "not run"])
def test_a_task_that_must_pass_failed_or_not_run_disqualifies(operator, task, outcome):
    kernel = kernel_file([workload(4)])
    results = results_file(operator, "000000a1", kernel, speedups=[2.0])
    tasks = results["results"][0]["tasks"]
    index = next(i for i, result in enumerate(tasks) if result["task"] == task)
    if outcome == "failed":
        tasks[index]["passed"] = False
    else:
        del tasks[index]
    write(operator, "000000a1", kernel, results)
    assert picked(operator, *call(4)) is None


def test_no_results_no_use(operator):
    write(operator, "000000a1", kernel_file([workload(4)]), results=None)
    assert picked(operator, *call(4)) is None


def test_results_of_other_code_are_not_the_kernels(operator):
    kernel = kernel_file([workload(4)])
    results = results_file(operator, "000000a1", kernel, speedups=[2.0])
    kernel["sources"]["kernel.py"] += "# changed since it was measured\n"
    write(operator, "000000a1", kernel, results)
    assert picked(operator, *call(4)) is None


def test_results_measured_on_another_machine_of_the_arch_are_not_read(operator):
    kernel = kernel_file([workload(4)])
    elsewhere = results_file(operator, "000000a1", kernel, speedups=[2.0]) | {"machine": another_machine()}
    write(operator, "000000a1", kernel, elsewhere)  # into that machine's directory
    assert picked(operator, *call(4)) is None


def test_a_results_file_in_another_machines_directory_is_refused(operator):
    kernel = kernel_file([workload(4)])
    results = results_file(operator, "000000a1", kernel, speedups=[2.0])
    write(operator, "000000a1", kernel, results)
    directory = Path(inspect.getfile(operator)).parent / "results" / kernel["arch"] / this_machine()
    (directory / "000000a1.results.json").write_text(json.dumps(results | {"machine": another_machine()}))
    with pytest.raises(ValueError, match=another_machine()):
        select(operator, call(4), {})


@pytest.mark.parametrize("other", ["arch", "requires"])
def test_a_kernel_for_another_arch_or_library_version_is_not_used(operator, other):
    change = {"arch": another_arch()} if other == "arch" else {"requires": {"triton": "==0.0.1"}}
    kernel = kernel_file([workload(4)]) | change
    write(operator, "000000a1", kernel, results_file(operator, "000000a1", kernel, speedups=[2.0]))
    assert picked(operator, *call(4)) is None


def test_a_kernel_file_in_another_archs_directory_is_refused(operator):
    kernel = kernel_file([workload(4)])
    write(operator, "000000a1", kernel, results=None)
    path = Path(inspect.getfile(operator)).parent / "impls" / kernel["arch"] / "000000a1.json"
    path.write_text(json.dumps(kernel | {"arch": another_arch()}))
    with pytest.raises(ValueError, match=another_arch()):
        select(operator, call(4), {})


def test_an_operator_whose_requires_are_unmet_has_no_kernel(operator):
    add(operator, "000000a1", [workload(4)], speedups=[2.0])
    operator.requires = {"torch": "==0.0.1"}
    assert picked(operator, *call(4)) is None


def test_a_call_the_operator_does_not_accept_has_no_kernel(operator):
    add(operator, "000000a1", [workload(4)], speedups=[2.0])
    a, b = call(4)
    assert picked(operator, a.double(), b) is None  # a dtype the definition has not


def test_a_call_with_an_argument_the_definition_has_not_raises(operator):
    with pytest.raises(TypeError):
        select(operator, call(4), {"bias": None})


def test_a_call_seen_before_is_given_what_it_was_given(operator):
    add(operator, "000000a1", [workload(4)], speedups=[2.0])
    a, b = call(4)
    first = select(operator, (a, b), {})
    assert select(operator, (a, b), {}) is first


def test_select_builds_nothing_and_a_kernel_that_cannot_be_built_raises_when_run(operator):
    kernel = kernel_file([workload(4)], source="def run(:\n")
    write(operator, "000000a1", kernel, results_file(operator, "000000a1", kernel, speedups=[2.0]))
    a, b = call(4)
    choice = select(operator, (a, b), {})
    assert choice.kernel.id == "000000a1"
    with pytest.raises(SyntaxError):
        choice.run(a, b)


def test_in_a_cuda_graph_a_call_run_before_keeps_its_kernel_and_one_first_seen_has_none(operator):
    add(operator, "000000a1", [workload((1, 16))], speedups=[2.0])
    run_before, first_seen = call(4), call(5)
    select(operator, run_before, {}).run(*run_before)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = select(operator, run_before, {})
        y = captured.run(*run_before)
        unseen = select(operator, first_seen, {})
    assert captured.kernel.id == "000000a1"
    assert unseen is None
    a, b = run_before
    a.copy_(torch.randn_like(a))
    graph.replay()
    assert torch.equal(y, a + b)
    assert picked(operator, *first_seen) == "000000a1"  # the capture kept nothing of it


def test_no_kernel_while_torch_compile_traces(operator):
    add(operator, "000000a1", [workload(4)], speedups=[2.0])
    seen = []

    @torch.compile
    def traced(a, b):
        seen.append(select(operator, (a, b), {}))
        return a + b

    traced(*call(4))
    assert seen == [None]


def test_api_runs_the_kernel_picked_and_the_fallback_where_none_is(operator):
    add(operator, "000000a1", [workload(4)], speedups=[2.0])
    function = dispatcher(operator, fallback=lambda a, b, negate=False: torch.zeros_like(a))
    a, b = call(4)
    assert torch.equal(function(a, b), a + b)
    assert torch.equal(function(*call(5)), torch.zeros(5, 8, device="cuda"))
    compiled = torch.compile(lambda a, b: function(a, b) * 2, fullgraph=True)
    assert torch.equal(compiled(a, b), (a + b) * 2)
    assert torch.equal(compiled(*call(5)), torch.zeros(5, 8, device="cuda"))


def test_two_apis_of_an_operator_each_fall_back_to_their_own_in_compiled_code(operator):
    add(operator, "000000a1", [workload(4)], speedups=[2.0])
    first = dispatcher(operator, fallback=lambda a, b, negate=False: torch.full_like(a, 1.0))
    second = dispatcher(operator, fallback=lambda a, b, negate=False: torch.full_like(a, 10.0))
    compiled = torch.compile(lambda a, b: first(a, b) + second(a, b), fullgraph=True)
    a, b = call(5)  # no kernel: each runs its own fallback
    assert torch.equal(compiled(a, b), torch.full_like(a, 11.0))
    a, b = call(4)
    assert torch.equal(compiled(a, b), (a + b) * 2)


def _call_targets(function, *args):
    """What the graph torch.compile traces of function calls."""
    targets = []

    def backend(graph, _):
        targets.extend(str(node.target) for node in graph.graph.nodes if node.op.startswith("call"))
        return graph.forward

    torch.compile(lambda *a: function(*a), backend=backend, fullgraph=True)(*args)
    return targets


def test_without_a_kernel_compiled_code_is_the_fallbacks_own(operator):
    function = dispatcher(operator, fallback=lambda a, b, negate=False: torch.sigmoid(a) * b)
    targets = _call_targets(function, *call(4))
    assert any("sigmoid" in target for target in targets)  # there for the compiler to fuse
    assert not any("aklr" in target for target in targets)


def test_with_a_kernel_for_other_calls_compiled_code_calls_the_custom_op(operator):
    add(operator, "000000a1", [workload(4)], speedups=[2.0])
    function = dispatcher(operator, fallback=lambda a, b, negate=False: torch.sigmoid(a) * b)
    (target,) = _call_targets(function, *call(5))
    assert target.startswith("aklr.")


@pytest.mark.parametrize("has_kernel", [False, True])
def test_the_custom_ops_in_compiled_code_are_those_of_operators_with_a_kernel(
    operator, monkeypatch, has_kernel
):
    if has_kernel:
        add(operator, "000000a1", [workload(4)], speedups=[2.0])
    monkeypatch.setattr(dispatch, "_dispatchers", [])
    for _ in range(2):
        dispatcher(operator, fallback=lambda a, b, negate=False: a)
    names = custom_ops_in_compiled_code()
    assert len(set(names)) == len(names) == (2 if has_kernel else 0)


def test_past_the_most_choices_kept_the_one_longest_unused_is_dropped(operator, monkeypatch):
    add(operator, "000000a1", [workload((2, 16))], speedups=[2.0])
    monkeypatch.setattr(dispatch, "_choices", OrderedDict())
    monkeypatch.setattr(dispatch, "MAX_CHOICES", 2)
    calls = {rows: call(rows) for rows in (4, 5, 6)}
    first = {rows: select(operator, calls[rows], {}) for rows in (4, 5)}
    assert select(operator, calls[4], {}) is first[4]  # used again before 6 comes: 5 is the longest unused
    select(operator, calls[6], {})
    assert select(operator, calls[4], {}) is first[4]  # kept
    again = select(operator, calls[5], {})  # dropped, and chosen again: the same kernel, another choice
    assert again is not first[5] and again.kernel.id == "000000a1"
