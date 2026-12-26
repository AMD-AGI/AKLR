# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's prefill all-reduce route (vLLM's ``CudaCommunicator.all_reduce`` under its TP group's
``_all_reduce_out_place``) on stand-ins of vLLM's TP group, its forward context and ``kimi_k3_all_reduce``: the op
on a MiniMax-M3 prefill step's rows, vLLM's own all-reduce on every other call."""

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.kimi_k3 import all_reduce, prefill_ar
from aklr.plugins.vllm.models.kimi_k3.all_reduce.contract import KIMI_K3_ALL_REDUCE
from aklr.plugins.vllm.models.minimax_m3.prefill_ar import CODEC, MIN_BYTES, WIDTH, takes

DECLARED = {declared.callee: declared for declared in hook.routes()}
ROUTE = DECLARED["vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator.all_reduce"]
ROWS = -(-MIN_BYTES // (WIDTH * 2))  # the fewest rows the route takes
REAL_KERNEL_GROUP = prefill_ar.kernel_group  # the fixture below stands it in


def _layer(module):
    """A stand-in of an attention layer whose class is defined in ``module``."""
    return type("Attention", (), {"__module__": module})()


@pytest.fixture(autouse=True)
def eager(monkeypatch):
    """No stream is capturing here; a ROCm build of torch with no visible device raises when asked."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


@pytest.fixture
def tp(monkeypatch):
    """vLLM's TP group of 4 with its device communicator, a forward context of MiniMax-M3's attention layers, the
    group set up and the op as recorders."""
    state = {"layers": {"model.layers.0.self_attn": _layer("vllm.models.minimax_m3.amd.model")}, "op": None}
    comm = object()
    distributed = ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: SimpleNamespace(world_size=4, device_communicator=comm)
    forward = ModuleType("vllm.forward_context")
    forward.is_forward_context_available = lambda: True
    forward.get_forward_context = lambda: SimpleNamespace(no_compile_layers=state["layers"])
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    monkeypatch.setitem(sys.modules, "vllm.forward_context", forward)
    monkeypatch.setattr(prefill_ar, "kernel_group", lambda device, width, codec, rows=1: object())

    def op(inp, tp_size, codec):
        state["op"] = (inp, tp_size, codec)
        return inp + 1

    monkeypatch.setattr(all_reduce, "kimi_k3_all_reduce", op)
    return comm, state


def test_the_route_is_on_the_tp_groups_device_communicator_for_vllm_0_35():
    assert ROUTE.caller == "vllm.distributed.parallel_state.GroupCoordinator._all_reduce_out_place"
    assert ROUTE.versions == ("0.35.0", "0.36.0")


def test_a_minimax_prefill_all_reduce_takes_the_op_at_the_codec(tp):
    comm, state = tp
    x = torch.zeros(ROWS, WIDTH, dtype=torch.bfloat16)
    out = ROUTE.route(comm, x)
    assert torch.equal(out, x + 1)
    inp, tp_size, codec = state["op"]
    assert inp is x and tp_size == 4 and codec == CODEC


@pytest.mark.parametrize(
    "rows, width, dtype",
    [(ROWS - 1, WIDTH, torch.bfloat16), (ROWS, 7168, torch.bfloat16), (ROWS, WIDTH, torch.float32)],
    ids=["under 64 MiB", "another width", "float32"],
)
def test_another_all_reduce_stays_vllms(tp, rows, width, dtype):
    comm, state = tp
    assert ROUTE.route(comm, torch.zeros(rows, width, dtype=dtype)) is FallbackReason.OUT_OF_CONTRACT
    assert state["op"] is None


def test_another_models_all_reduce_stays_vllms(tp):
    comm, state = tp
    state["layers"] = {"model.layers.0.self_attn": _layer("vllm.models.glm5.amd.model")}
    assert ROUTE.route(comm, torch.zeros(ROWS, WIDTH, dtype=torch.bfloat16)) is FallbackReason.OUT_OF_CONTRACT
    assert state["op"] is None


def test_another_groups_all_reduce_stays_vllms(tp):
    _, state = tp
    assert (
        ROUTE.route(object(), torch.zeros(ROWS, WIDTH, dtype=torch.bfloat16))
        is FallbackReason.OUT_OF_CONTRACT
    )
    assert state["op"] is None


def test_a_width_the_tp_group_declines_stays_vllms(tp, monkeypatch):
    comm, state = tp
    monkeypatch.setattr(prefill_ar, "kernel_group", lambda device, width, codec, rows=1: None)
    assert ROUTE.route(comm, torch.zeros(ROWS, WIDTH, dtype=torch.bfloat16)) is FallbackReason.NO_WORKLOAD
    assert state["op"] is None


def test_a_rank_whose_dispatcher_declines_an_agreed_call_raises(tp, monkeypatch):
    comm, _ = tp
    monkeypatch.setattr(
        all_reduce, "kimi_k3_all_reduce", lambda inp, tp_size, codec: FallbackReason.NO_WORKLOAD
    )
    with pytest.raises(RuntimeError, match="declines"):
        ROUTE.route(comm, torch.zeros(ROWS, WIDTH, dtype=torch.bfloat16))


def test_takes_only_eager_calls_with_the_contract_on(monkeypatch):
    x = torch.zeros(ROWS, WIDTH, dtype=torch.bfloat16)
    assert takes(x, 4)
    assert not takes(x, 8)
    monkeypatch.setattr(env, "disabled_contracts", lambda: frozenset({"kimi_k3_all_reduce@1.0"}))
    assert not takes(x, 4)
    monkeypatch.undo()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert not takes(x, 4)


def _committed_runtime():
    """The ``runtime`` module of the committed kernel the route's calls dispatch to (TP 4, ``CODEC``, ``WIDTH``
    wide), run on the CPU (the group's state; no GPU until ``setup``), and the rows its schema declares."""
    for path in committed_schema_paths(op_dir(KIMI_K3_ALL_REDUCE.op_package)):
        schema = json.loads(path.read_text(encoding="utf-8"))
        if (
            schema["attrs"] == {"tp_size": 4, "codec": CODEC}
            and schema["axes"]["hidden_size"]["value"] == WIDTH
        ):
            sources = {source["path"]: source["content"] for source in schema["kernel"]["sources"]}
            module = ModuleType("tests_minimax_m3_prefill_ar_committed_runtime")
            exec(sources["runtime.py"], module.__dict__)  # noqa: S102
            return module, [w["axes"]["n_tokens"] for w in schema["workloads"]]
    raise AssertionError("no committed schema of kimi_k3_all_reduce takes the route's calls")


def test_the_all_reduce_runs_on_its_tables_workgroups_and_on_all_of_grid_past_it():
    """Rows within a bound of the table run on its workgroups, at most GRID; rows past every bound on all of GRID;
    the peer buffer and the counters stay GRID's whatever a call runs on."""
    runtime, rows = _committed_runtime()
    bounds = [bound for bound, _ in runtime.WORKGROUPS]
    assert bounds == sorted(bounds)
    assert all(0 < n <= runtime.GRID for _, n in runtime.WORKGROUPS)
    for n in [*rows, 1, 65536]:
        expected = next((w for bound, w in runtime.WORKGROUPS if n <= bound), runtime.GRID)
        assert runtime.workgroups(n) == expected
    assert runtime.workgroups((bounds[-1] if bounds else 0) + 1) == runtime.GRID
    region = runtime.layout(4)["region"]
    peer = -(-(4 * runtime.GRID * region + runtime.GROUP_FAILED_TAIL) // 4096) * 4096
    assert runtime.layout(4)["peer"] == peer
    runtime.WORKGROUPS = ((8192, 32), (16384, 64))
    assert [runtime.workgroups(n) for n in (1, 8192, 8193, 16384, 16385)] == [32, 32, 64, 64, runtime.GRID]
    assert runtime.layout(4)["peer"] == peer


def test_vllms_batch_invariant_mode_stays_vllms(tp, monkeypatch):
    """The route's size cutoff and rank-owned shares make its sum depend on the batch: under VLLM_BATCH_INVARIANT the
    all-reduce is vLLM's."""
    comm, state = tp
    x = torch.zeros(ROWS, WIDTH, dtype=torch.bfloat16)
    envs = ModuleType("vllm.envs")
    envs.VLLM_BATCH_INVARIANT = True
    vllm = sys.modules["vllm"]
    monkeypatch.setattr(vllm, "envs", envs, raising=False)
    assert ROUTE.route(comm, x) is FallbackReason.OUT_OF_CONTRACT
    assert state["op"] is None
    envs.VLLM_BATCH_INVARIANT = False
    assert torch.equal(ROUTE.route(comm, x), x + 1)


@pytest.mark.parametrize(("rows", "taken"), [(65536, True), (65537, False)])
def test_no_more_rows_than_kimi_k3_all_reduce_takes_are_the_routes(tp, rows, taken):
    """A call the op's contract does not take would pass the group's one-row probe and then raise on the rank that
    declines it: past the contract's rows the call is vLLM's. (Meta tensors: no 800 MB allocation.)"""
    assert KIMI_K3_ALL_REDUCE.axes["n_tokens"].hi == 65536
    comm, state = tp
    x = torch.empty(rows, WIDTH, dtype=torch.bfloat16, device="meta")
    out = ROUTE.route(comm, x)
    assert (state["op"] is not None) is taken
    assert taken or out is FallbackReason.OUT_OF_CONTRACT


def test_an_operand_off_the_ops_alignment_reaches_it_as_an_aligned_copy(tp):
    """A rank that declined for the address would leave the others waiting in the collective: the call is cloned."""
    comm, state = tp
    x = torch.zeros(ROWS * WIDTH + 1, dtype=torch.bfloat16)[1:].view(ROWS, WIDTH)
    assert x.data_ptr() % 16 != 0
    out = ROUTE.route(comm, x)
    inp = state["op"][0]
    assert inp.data_ptr() % 16 == 0 and inp is not x and torch.equal(inp, x) and torch.equal(out, inp + 1)


@pytest.mark.parametrize(
    "make",
    [
        lambda: torch.zeros(WIDTH, ROWS, dtype=torch.bfloat16).t(),
        lambda: torch.zeros(ROWS * 2, WIDTH, dtype=torch.bfloat16)[::2],
        lambda: torch.zeros(1, ROWS, WIDTH, dtype=torch.bfloat16),
    ],
    ids=["transposed", "strided rows", "three dimensions"],
)
def test_an_operand_that_is_not_a_contiguous_matrix_stays_vllms(tp, make):
    comm, state = tp
    assert ROUTE.route(comm, make()) is FallbackReason.OUT_OF_CONTRACT
    assert state["op"] is None


def test_a_call_outside_a_forward_stays_vllms(tp):
    comm, state = tp
    sys.modules["vllm.forward_context"].is_forward_context_available = lambda: False
    assert ROUTE.route(comm, torch.zeros(ROWS, WIDTH, dtype=torch.bfloat16)) is FallbackReason.OUT_OF_CONTRACT
    assert state["op"] is None


def test_while_exporting_the_dispatcher_sees_every_call_of_a_declined_width_as_it_is(tp, monkeypatch):
    """The export counts the model's all-reduces: the width's probe is its first call's rows, each later call is
    asked too (kimi_k3's own entry does the same)."""
    comm, _ = tp
    asked = []
    monkeypatch.setattr(prefill_ar, "kernel_group", REAL_KERNEL_GROUP)
    prefill_ar.kernel_group.cache_clear()
    monkeypatch.setattr(
        sys.modules["vllm.distributed"],
        "get_tp_group",
        lambda: SimpleNamespace(world_size=4, device_communicator=comm, cpu_group=None),
    )
    monkeypatch.setattr(
        sys.modules["vllm.distributed"], "get_pp_group", lambda: SimpleNamespace(world_size=1), raising=False
    )

    def serving(x, tp_size, codec):
        asked.append(x.shape[0])
        return FallbackReason.NO_SCHEMA

    monkeypatch.setattr(all_reduce, "kimi_k3_all_reduce", SimpleNamespace(serving=serving))
    monkeypatch.setenv("AKLR_EXPORT", "1")
    env.reset_cache("AKLR_EXPORT")
    for rows in (ROWS, ROWS, ROWS + 1):
        assert ROUTE.route(comm, torch.zeros(rows, WIDTH, dtype=torch.bfloat16)) is FallbackReason.NO_WORKLOAD
    assert asked == [ROWS, ROWS, ROWS + 1]
    prefill_ar.kernel_group.cache_clear()
