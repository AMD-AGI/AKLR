# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR's mono kernels for sglang: a model declared is registered with sglang by the path of its spec, and
choose_kernels picks the kernels of a model's part, on models and an operator made up for the test. Run
where sglang is installed.
"""

import dataclasses
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

sglang_spec = pytest.importorskip("sglang.kernels.plugin_kernels.amd.spec")

from aklr.core.operator import Operator  # noqa: E402 - after the skip
from aklr.plugins.sglang import monokernels  # noqa: E402 - after the skip
from aklr.plugins.sglang.monokernels import SglMonokernel, choose  # noqa: E402 - after the skip
from tests.fake_op import kernels as fake  # noqa: E402 - after the skip
from tests.machine import in_processes, needs_gpus  # noqa: E402 - after the skip

MODEL = SglMonokernel(
    package="made_up.model", architecture="MadeUpForCausalLM", model_type="made_up", version=">=0"
)
DRAFT = dataclasses.replace(MODEL, architecture="MadeUpForCausalLMNextN", spec="draft")


@pytest.fixture(autouse=True)
def registry(monkeypatch):
    """sglang's registry of specs, empty for the test: a backend's, by architecture and model type."""
    specs: dict = {}
    monkeypatch.setattr(sglang_spec, "_REGISTRY", specs)
    return specs


def declare(monkeypatch, *models: SglMonokernel) -> None:
    """These as the models the plugin's directories declare."""
    monkeypatch.setattr(monokernels, "declared", lambda: list(models))


def test_a_model_declared_is_registered_with_sglang_by_the_path_of_its_spec(monkeypatch, registry, logged):
    declare(monkeypatch, MODEL, DRAFT)
    monokernels.register()
    assert registry == {
        "amd": {
            ("MadeUpForCausalLM", "made_up"): "made_up.model.spec:SPEC",
            ("MadeUpForCausalLMNextN", "made_up"): "made_up.model.draft:SPEC",  # in another module
        }
    }
    assert logged == [
        "made_up.model.spec:SPEC serves the steps of MadeUpForCausalLM",
        "made_up.model.draft:SPEC serves the steps of MadeUpForCausalLMNextN",
    ]


@pytest.mark.parametrize("off", ["AKLR_PLUGIN", "AKLR_PLUGIN_SGLANG"])
def test_nothing_is_registered_with_the_plugin_switched_off(monkeypatch, registry, off):
    declare(monkeypatch, MODEL)
    monkeypatch.setenv(off, "0")
    monokernels.register()
    assert not registry


def test_a_model_declared_for_another_sglang_is_not_registered(monkeypatch, registry, logged):
    declare(monkeypatch, dataclasses.replace(MODEL, version="==0.0.1"))
    monokernels.register()
    assert not registry
    (line,) = logged
    assert line.startswith("made_up.model.spec:SPEC is not served") and line.endswith("is not ==0.0.1")


def test_a_model_another_plugin_serves_too_is_told_with_the_way_to_choose(monkeypatch):
    config = SimpleNamespace(architectures=[MODEL.architecture], model_type=MODEL.model_type)
    declare(monkeypatch, MODEL)
    monokernels.register()
    assert monokernels.conflict_reasons(config) == []
    sglang_spec.register(backend="amd", architecture=MODEL.architecture, path="other.spec:SPEC")
    (reason,) = monokernels.conflict_reasons(config)
    assert "SGLANG_PLUGINS" in reason


def test_a_model_declared_outside_the_directory_is_not_taken():
    monokernels.sgl_monokernel(package="elsewhere.model", architecture="A", model_type="a", version=">=0")
    try:
        assert monokernels._declared[-1].package == "elsewhere.model"
        assert all(model.package != "elsewhere.model" for model in monokernels.declared())
    finally:
        monokernels._declared.pop()


def chosen(given: tuple[type[Operator], tuple[int, ...], int | None, bool]) -> list[str]:
    """In a rank: what choose_kernels gives for calls of the numbers of rows given, then for calls of 4, 8
    and 5 rows: the operator's kernel, none, or the error's text. The runtime of the rank given picks no
    kernel; with check, the check switch is on.
    """
    operator, looked_for, without, check = given
    os.environ[choose.CHECK_ENV] = "1" if check else "0"
    if dist.get_rank() == without:
        choose.select = lambda *_: None
    calls = {f"{rows} rows": {"x": torch.ones(rows, 8, device="cuda")} for rows in looked_for}
    try:
        kernel_of = choose.choose_kernels(operator, calls)
    except RuntimeError as error:
        return [str(error)]
    runs = []
    for rows in (4, 8, 5):
        x = torch.ones(rows, 8, device="cuda")
        try:
            kernel = kernel_of(x=x)
            # the kernel sums the 2 ranks' ones
            runs.append("none" if kernel is None else {2.0: "kernel"}[kernel(x=x)[0, 0].item()])
        except RuntimeError as error:
            runs.append(str(error))
    return runs


@needs_gpus(2)
def test_a_call_runs_the_kernel_qualified_for_it_where_every_rank_picks_it(dist_operator):
    kernel = fake.kernel_file([fake.dist_workload(2)], fake.DIST_SOURCE)
    fake.write(dist_operator, "000000e1", kernel, fake.results_file(dist_operator, "000000e1", kernel, [2.0]))
    # a kernel for 4 rows alone: a step's call of other rows is like no call a kernel was picked for
    for kernel, *unlike in in_processes(chosen, (dist_operator, (4,), None, False), [0, 1]):
        assert kernel == "kernel"
        assert all("unlike any call a kernel was picked for" in text and "x is" in text for text in unlike)


@needs_gpus(2)
def test_a_call_no_kernel_is_picked_for_raises_on_every_rank_alike_telling_why(dist_operator):
    kernel = fake.kernel_file([fake.dist_workload(2)], fake.DIST_SOURCE)
    fake.write(dist_operator, "000000e1", kernel, None)
    of_ranks = in_processes(chosen, (dist_operator, (4, 8), None, False), [0, 1])
    assert of_ranks[0] == of_ranks[1]
    (text,) = of_ranks[0]
    assert text.startswith(
        f"{dist_operator.name} has no kernel for 4 rows, 8 rows: kernel 000000e1: it has no"
    )
    assert "000000e1.results.json" in text and "AKLR_PLUGIN_SGLANG_MONO_CHECK=1" in text

    fake.write(dist_operator, "000000e1", kernel, fake.results_file(dist_operator, "000000e1", kernel, [2.0]))
    of_ranks = in_processes(chosen, (dist_operator, (4, 8), None, False), [0, 1])
    assert of_ranks[0] == of_ranks[1]
    (text,) = of_ranks[0]
    assert text.startswith(
        f"{dist_operator.name} has no kernel for 8 rows: its kernels (000000e1) are qualified on other"
    )
    # rank 1 picks none: neither runs it
    of_ranks = in_processes(chosen, (dist_operator, (4,), 1, False), [0, 1])
    assert of_ranks[0] == of_ranks[1]
    (text,) = of_ranks[0]
    assert text.startswith(
        f"{dist_operator.name} has no kernel for 4 rows: the ranks differ: kernel 000000e1 of"
    )


@needs_gpus(2)
def test_with_the_check_switch_on_a_call_without_a_kernel_is_told_none(dist_operator):
    kernel = fake.kernel_file([fake.dist_workload(2)], fake.DIST_SOURCE)
    fake.write(dist_operator, "000000e1", kernel, fake.results_file(dist_operator, "000000e1", kernel, [2.0]))
    assert (
        in_processes(chosen, (dist_operator, (4, 8), None, True), [0, 1]) == [["kernel", "none", "none"]] * 2
    )


def test_the_check_switch_is_off_unless_set_to_1(monkeypatch):
    monkeypatch.delenv(choose.CHECK_ENV, raising=False)
    assert not choose.is_checking()
    monkeypatch.setenv(choose.CHECK_ENV, "1")
    assert choose.is_checking()
    monkeypatch.setenv(choose.CHECK_ENV, "yes")
    with pytest.raises(ValueError, match="AKLR_PLUGIN_SGLANG_MONO_CHECK"):
        choose.is_checking()


def test_kernels_of_an_operator_of_one_gpu_are_chosen_and_an_unlike_call_is_told(monkeypatch, operator):
    ran = []
    kernel = SimpleNamespace(id="000000a1", code_hash=lambda: "c0de")
    picked = SimpleNamespace(kernel=kernel, run=lambda **call: ran.append(call) or call["a"] + call["b"])
    monkeypatch.setattr(choose, "select", lambda operator, args, call: picked)
    monkeypatch.setattr(choose.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(
        choose.dist, "all_gather_object", lambda of_ranks, mine: of_ranks.__setitem__(0, mine)
    )
    monkeypatch.setenv(choose.CHECK_ENV, "0")
    assert not issubclass(operator, choose.DistOperator)
    stand_in = {"a": torch.ones(4, 8), "b": torch.ones(4, 8), "negate": False}
    kernel_of = choose.choose_kernels(operator, {"4 rows": stand_in})
    assert ran == [stand_in]  # the kernel is run once on the call that stands for a step's
    call = {"a": torch.zeros(4, 8), "b": torch.ones(4, 8), "negate": False}
    assert kernel_of(**call) is picked.run
    # a call of other rows: told by its inputs' names, which a single-GPU operator's fingerprint starts at
    unlike = {"a": torch.zeros(5, 8), "b": torch.ones(4, 8), "negate": False}
    with pytest.raises(RuntimeError, match=r"unlike any call a kernel was picked for.*: a is \(") as error:
        kernel_of(**unlike)
    assert "ranks is" not in str(error.value) and "b is" not in str(error.value)
