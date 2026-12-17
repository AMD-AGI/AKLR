# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1's two Engram layers on vLLM under TP (CPU): vLLM's model prologue stages each layer's rows
(Engram.prepare_embeddings), and each layer gathers them, projects its shard of wkv and runs its sharded gate. The
routes keep vLLM's lookups, run both layers' projections by deepseek_v41_engram_kv once the second layer's rows are
staged, and serve each layer's Engram.forward with vLLM's unsharded gate on the output kept for it. Any other step,
and layers, a step or a verdict any rank does not take, is vLLM's.

The routes agree on a pair of layers for as long as the second lives: every test here has layers of its own."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook, ranks
from aklr.plugins.vllm.models.deepseek_v41.engram_kv import api

ENGRAM = "vllm.models.deepseek_v41.common.engram.Engram"
ROUTES = {
    declared.callee: declared for declared in hook.routes() if declared.route.__module__ == api.__name__
}
PREPARE = ROUTES[f"{ENGRAM}.prepare_embeddings"].route
FORWARD = ROUTES[f"{ENGRAM}.forward"].route

TP, HC, DIM, HEADS, HEAD_DIM, MAX_TOKENS, T = 4, 4, 128, 24, 32, 64, 6
N_COLS, IN_DIM = (HC + 1) * DIM // TP, HEADS * HEAD_DIM
PACKAGE = "kernels.engram_kv"


class RocmEngram(SimpleNamespace):
    """vLLM's RocmEngram as the routes read it: hashed by identity, weakly referenced."""

    __hash__ = object.__hash__


class Op:
    """The op as the routes see it: dispatch's verdict (``reason``: None when it serves) and the calls, each
    answering the output it is handed, filled, kept in ``outputs``."""

    def __init__(self):
        self.reason, self.declines, self.asked, self.calls, self.outputs = None, None, [], [], []

    def serving(self, *args, **kwargs):
        self.asked.append((args, kwargs))
        return self.reason or SimpleNamespace(misc={"module_name": f"{PACKAGE}.kernel"})

    def __call__(self, *args, **kwargs):
        if self.declines is not None:
            return self.declines
        self.calls.append((args, kwargs))
        kv = kwargs["kv"]
        kv.copy_(torch.randn(kv.shape))
        self.outputs.append(kv)
        return kv


@pytest.fixture
def op(monkeypatch):
    fake = Op()
    monkeypatch.setattr(api, "deepseek_v41_engram_kv", fake)
    return fake


@pytest.fixture
def vllm(monkeypatch):
    """vLLM's TP group of four with --monokernel on, as the routes read it, its CPU group this rank alone until
    ``peers`` sets one; vLLM's lookups and unsharded gate, recorded; the kernel's group set up (``group``: None
    where it cannot be), the packages asked recorded. An earlier test's staged first layer is dropped: a second
    layer staged at a token count no step has ends any step."""
    seen = SimpleNamespace(lookups=[], gates=[], monokernel=True, group=object(), packages=[])
    tp_group = SimpleNamespace(rank_in_group=0, world_size=TP, cpu_group=None)

    def post_wkv(self, hidden_states, kv, token_mask, num_kv_tokens):
        seen.gates.append((self, hidden_states, kv, token_mask, num_kv_tokens))
        return hidden_states + 1

    modules = {
        "vllm.distributed": {"get_tp_group": lambda: tp_group},
        "vllm.models.deepseek_v41.amd.engram": {"RocmEngram": RocmEngram},
        "vllm.models.deepseek_v41.amd.ops": {"monokernel_cdna3_or_4": lambda: seen.monokernel},
        "vllm.models.deepseek_v41.common.engram": {"Engram": SimpleNamespace(_post_wkv=post_wkv)},
    }
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(api, "original", lambda route: lambda engram, hash_ids: seen.lookups.append(engram))

    def group(device, package, groups, what, contract_id):
        seen.packages.append(package)
        return seen.group

    monkeypatch.setattr(ranks, "group", group)
    assert PREPARE(engram(1), hashes(MAX_TOKENS + 1)) is None
    seen.lookups.clear()
    seen.tp = tp_group
    return seen


@pytest.fixture
def peers(monkeypatch, vllm):
    """The TP group's CPU group as torch.distributed reaches it: an all-gather of objects puts this rank's object in
    its own place and the next one of the list returned in every other rank's."""
    vllm.tp.cpu_group, said = object(), []

    def all_gather_object(gathered, obj, group=None):
        assert group is vllm.tp.cpu_group
        gathered[:] = [said.pop(0)] * len(gathered)
        gathered[vllm.tp.rank_in_group] = obj

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: TP)
    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    return said


def engram(index, **changed):
    """vLLM's RocmEngram of Engram layer ``index`` on a TP rank of four: its table's six hash columns of 24, its
    staged rows, and its shard of wkv as vLLM's 32 x 32 block-scaled MXFP8 linear keeps it."""
    layer = RocmEngram(
        layer_hash_index=index,
        kv_shards=TP,
        hc_mult=HC,
        dim=DIM,
        embed_tokens=SimpleNamespace(
            tp_size=TP, dp_size=1, cpu_offload=False, part_n_hash_cols=HEADS // TP, n_hash_cols=HEADS
        ),
        _prefetch_stream=None,
        use_sequence_parallel=False,
        _batch=None,
        _gather_columns=None,
        staged_rows=torch.randn(MAX_TOKENS, HEADS // TP, HEAD_DIM).to(torch.bfloat16),
        wkv=SimpleNamespace(
            weight=torch.zeros(N_COLS, IN_DIM, dtype=torch.float8_e4m3fn),
            weight_scale=torch.zeros(N_COLS // 32, IN_DIM // 32, dtype=torch.uint8),
            bias=None,
            weight_preshuffled=None,
        ),
    )
    vars(layer).update(changed)
    return layer


def layers(**changed):
    return engram(0, **changed), engram(1, **changed)


def hashes(n_tokens=T):
    return torch.zeros(n_tokens, HEADS, dtype=torch.int64)


def hidden(n_tokens=T):
    return torch.randn(n_tokens, HC, DIM).to(torch.bfloat16)


def step(first, second, n_tokens=T):
    """The model's prologue of a step: each layer's rows staged, in order."""
    assert PREPARE(first, hashes(n_tokens)) is None
    assert PREPARE(second, hashes(n_tokens)) is None


def test_both_layers_are_projected_in_one_call_once_the_second_layers_rows_are_staged(op, vllm):
    first, second = layers()
    assert PREPARE(first, hashes()) is None
    assert vllm.lookups == [first] and op.calls == []
    assert PREPARE(second, hashes()) is None
    assert vllm.lookups == [first, second]
    ((args, kwargs),) = op.calls
    assert torch.equal(args[0], first.staged_rows[:T]) and torch.equal(args[1], second.staged_rows[:T])
    assert args[2:] == (first.wkv.weight, first.wkv.weight_scale, second.wkv.weight, second.wkv.weight_scale)
    # the output, of a width no input carries: both layers' whole wkv outputs
    assert kwargs.keys() == {"tp_size", "kv"} and kwargs["tp_size"] == TP
    assert kwargs["kv"].shape == (2, T, TP * N_COLS) and kwargs["kv"].dtype == torch.bfloat16
    assert op.asked[0][1]["kv"] is kwargs["kv"]
    # the kernel's group, of the package dispatch serves the call from
    assert vllm.packages == [PACKAGE]


def test_each_layers_gate_is_vllms_unsharded_one_on_its_kept_output(op, vllm):
    first, second = layers()
    step(first, second)
    x, mask = hidden(), torch.ones(T, dtype=torch.bool)
    out = FORWARD(first, x, hashes(), mask)
    ((engram_, hidden_states, kv, token_mask, n_tokens),) = vllm.gates
    assert engram_ is first and hidden_states is x and token_mask is mask and n_tokens == T
    ((first_kv, whole),) = op.outputs
    assert torch.equal(kv, first_kv) and kv.data_ptr() == first_kv.data_ptr()
    assert torch.equal(out, x + 1)
    assert FORWARD(second, hidden(), hashes()) is not FallbackReason.OUT_OF_CONTRACT
    assert vllm.gates[1][0] is second and vllm.gates[1][3] is None
    assert torch.equal(vllm.gates[1][2], whole) and vllm.gates[1][2].data_ptr() == whole.data_ptr()
    # once a step: a second call is vLLM's
    assert FORWARD(first, x, hashes(), mask) is FallbackReason.OUT_OF_CONTRACT
    assert len(vllm.gates) == 2


def test_the_kept_output_of_a_step_the_op_did_not_serve_is_dropped(op, vllm):
    first, second = layers()
    step(first, second)
    # the next step's tokens are past the op's: vLLM's, and nothing kept of the step before
    step(first, second, api.MAX_TOKENS + 1)
    assert len(op.calls) == 1
    assert (
        FORWARD(first, hidden(api.MAX_TOKENS + 1), hashes(api.MAX_TOKENS + 1))
        is FallbackReason.OUT_OF_CONTRACT
    )
    assert FORWARD(second, hidden(api.MAX_TOKENS + 1), hashes(api.MAX_TOKENS + 1)) is (
        FallbackReason.OUT_OF_CONTRACT
    )
    assert vllm.gates == []


def test_a_gate_of_other_tokens_than_the_kept_output_is_vllms(op, vllm):
    first, second = layers()
    step(first, second)
    assert FORWARD(first, hidden(T - 1), hashes(T - 1)) is FallbackReason.OUT_OF_CONTRACT
    assert FORWARD(second, hidden(T - 1), hashes()) is FallbackReason.OUT_OF_CONTRACT
    assert vllm.gates == []


@pytest.mark.parametrize("n_tokens", [1, api.MAX_TOKENS])
def test_one_to_the_most_tokens_of_a_mono_decode_step_are_served(op, vllm, n_tokens):
    first, second = layers()
    step(first, second, n_tokens)
    assert op.calls[0][0][0].shape[0] == n_tokens


def test_a_step_staged_out_of_order_or_of_other_tokens_is_vllms(op, vllm):
    first, second = layers()
    # the second layer alone, the first twice, then layers of other token counts
    assert PREPARE(second, hashes()) is None
    assert PREPARE(first, hashes()) is None and PREPARE(first, hashes()) is None
    assert PREPARE(second, hashes(T + 1)) is None
    assert op.asked == [] and len(vllm.lookups) == 4
    # a third Engram layer forgets the first
    third = engram(2)
    step(first, third)
    assert PREPARE(second, hashes()) is None
    assert op.asked == []


def without_monokernel(vllm, first, second):
    vllm.monokernel = False


def setter(name, value):
    return lambda vllm, first, second: setattr(second, name, value)


def table(name, value):
    return lambda vllm, first, second: setattr(second.embed_tokens, name, value)


def wkv(name, value):
    return lambda vllm, first, second: setattr(second.wkv, name, value)


LAYERS_OUT_OF_CONTRACT = {
    "without_monokernel": without_monokernel,
    "another_engram_class": lambda vllm, first, second: setattr(
        sys.modules["vllm.models.deepseek_v41.amd.engram"], "RocmEngram", type("Other", (), {})
    ),
    "an_unsharded_projection": setter("kv_shards", 1),
    "a_tp_group_of_eight": lambda vllm, first, second: setattr(vllm.tp, "world_size", 2 * TP),
    "a_table_split_over_two_ranks": table("tp_size", 2),
    "a_dp_sharded_table": table("dp_size", 2),
    "an_offloaded_table": table("cpu_offload", True),
    "a_prefetch_stream": setter("_prefetch_stream", object()),
    "sequence_parallel": setter("use_sequence_parallel", True),
    "a_batched_lookup": setter("_batch", object()),
    "a_models_column_gather": setter("_gather_columns", lambda x: x),
    "a_bf16_weight": wkv("weight", torch.zeros(N_COLS, IN_DIM, dtype=torch.bfloat16)),
    "a_scale_row_a_weight_row": wkv("weight_scale", torch.zeros(N_COLS, IN_DIM // 32, dtype=torch.uint8)),
    "a_bias": wkv("bias", torch.zeros(N_COLS)),
    "a_weight_shuffled_in_place": lambda vllm, first, second: setattr(
        second.wkv, "weight_preshuffled", second.wkv.weight
    ),
    "a_projection_of_another_width": wkv(
        "weight", torch.zeros(2 * N_COLS, IN_DIM, dtype=torch.float8_e4m3fn)
    ),
    "rows_of_another_width": setter("staged_rows", torch.zeros(MAX_TOKENS, HEADS // TP, 2 * HEAD_DIM)),
}


@pytest.mark.parametrize("case", LAYERS_OUT_OF_CONTRACT)
def test_layers_out_of_contract_are_vllms(op, vllm, case):
    first, second = layers()
    LAYERS_OUT_OF_CONTRACT[case](vllm, first, second)
    step(first, second)
    assert op.asked == [] and op.calls == [] and vllm.lookups == [first, second]
    assert FORWARD(first, hidden(), hashes()) is FallbackReason.OUT_OF_CONTRACT
    assert FORWARD(second, hidden(), hashes()) is FallbackReason.OUT_OF_CONTRACT


def test_a_preshuffled_copy_beside_the_row_major_weight_is_served(op, vllm):
    first, second = layers()
    second.wkv.weight_preshuffled = second.wkv.weight.clone()
    step(first, second)
    assert len(op.calls) == 1


def test_layers_another_rank_does_not_take_are_vllms_on_every_rank(op, vllm, peers):
    first, second = layers()
    peers.append(False)
    step(first, second)
    # agreed once for the pair
    step(first, second)
    assert op.asked == [] and peers == []


def test_where_the_dispatcher_declines_no_rank_calls_and_the_verdict_stays(op, vllm):
    first, second = layers()
    op.reason = FallbackReason.NO_WORKLOAD
    step(first, second)
    step(first, second)
    assert len(op.asked) == 1 and op.calls == []
    assert FORWARD(first, hidden(), hashes()) is FallbackReason.OUT_OF_CONTRACT


def test_a_verdict_is_agreed_for_each_token_count(op, vllm):
    first, second = layers()
    step(first, second)
    step(first, second, T + 6)
    step(first, second)
    assert [asked[0][0].shape[0] for asked in op.asked] == [T, T + 6] and len(op.calls) == 3


def test_where_another_rank_declines_every_rank_falls_back(op, vllm, peers):
    vllm.tp.rank_in_group = 2
    first, second = layers()
    peers.extend([True, FallbackReason.NOT_MEASURED.value])
    step(first, second)
    assert op.calls == [] and peers == []


def test_where_the_peer_memory_cannot_be_set_up_every_rank_falls_back(op, vllm):
    vllm.group = None
    first, second = layers()
    step(first, second)
    assert len(op.asked) == 1 and op.calls == []
    assert FORWARD(first, hidden(), hashes()) is FallbackReason.OUT_OF_CONTRACT


def test_a_dispatcher_that_declines_after_the_ranks_agreed_raises(op, vllm):
    first, second = layers()
    step(first, second)
    op.declines = FallbackReason.NOT_QUALIFIED
    with pytest.raises(RuntimeError, match="deepseek_v41_engram_kv@1.0"):
        step(first, second)


def test_the_routes_are_installed_together():
    declared = list(ROUTES.values())
    assert len(declared) == 2
    assert (
        ROUTES[f"{ENGRAM}.prepare_embeddings"].caller
        == "vllm.models.deepseek_v41.amd.model.DeepseekV4Model.forward"
    )
    assert (
        ROUTES[f"{ENGRAM}.forward"].caller
        == "vllm.models.deepseek_v41.amd.mono_decode.MonoDecodeLayer.__call__"
    )
    assert len({d.group for d in declared}) == 1 and declared[0].group is not None
    assert {d.versions for d in declared} == {("0.35.0",)}
