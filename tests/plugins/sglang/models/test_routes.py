# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the model routes leave to sglang before asking an op, on stand-ins of sglang 0.5.23 (and
of 0.5.22's forward context, for a route that declares both)."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.deepseek_v2 import api as deepseek_v2
from aklr.plugins.sglang.models.kimi_k3 import api as kimi_k3
from aklr.plugins.sglang.models.kimi_k3 import failstop
from aklr.plugins.sglang.models.qwen2_moe import api as qwen2_moe
from aklr.plugins.sglang.models.qwen3_5 import api as qwen3_5
from aklr.plugins.sglang.models.qwen3_moe import api as qwen3_moe
from aklr.plugins.sglang.models.qwen3_next import api as qwen3_next

ROUTES = {declared.target: declared.route for declared in hook.routes()}
DEEPSEEK_V2_MOE = ROUTES["sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_normal"]
QWEN2_ROUTER_EXPERTS = ROUTES["sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock._forward_router_experts"]
QWEN3_MOE = ROUTES["sglang.srt.models.qwen3_moe.Qwen3MoeSparseMoeBlock.forward_normal"]
MLA_OUTPUT_GATE = ROUTES["sglang.srt.models.kimi_k3.KimiK3MLAAttention._compute_output_gate"]
DCP_VERIFY = ROUTES["sglang.srt.layers.attention.aiter_backend.AiterAttnBackend._forward_verify_dcp"]
GDN = {
    qwen3_5: ROUTES["sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward"],
    qwen3_next: ROUTES["sglang.srt.models.qwen3_next.Qwen3GatedDeltaNet.forward"],
}


@pytest.fixture
def moe_checks(monkeypatch):
    """The checks after DeepSeek-V2's own, recorded when reached, which send the call back to sglang."""
    reached = []
    monkeypatch.setattr(deepseek_v2.moe_blocks, "runtime_falls_back", lambda: reached.append(True) or True)
    for op in ("deepseek_v2_mxfp4_moe", "deepseek_v2_fp8_moe"):
        monkeypatch.setattr(deepseek_v2, op, lambda **_: pytest.fail("an op was asked"))
    return reached


def padding_bound(bound):
    """sglang 0.5.23's forward context, its MoE padding bound ``bound``."""
    return SimpleNamespace(moe_num_token_non_padded=lambda: bound)


def forward_context(monkeypatch, context):
    """sglang's forward context module, ``context`` the active context."""
    module = ModuleType("sglang.srt.model_executor.forward_context")
    module.has_forward_context = lambda: True
    module.get_forward_context = lambda: context
    monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.mark.parametrize(
    ("bound", "masked"), [(None, False), (torch.tensor([3]), True)], ids=["no_padding", "padded_rows"]
)
def test_a_deepseek_v2_moe_whose_padded_rows_sglang_masks_stays_on_sglang(
    monkeypatch, moe_checks, bound, masked
):
    """sglang 0.5.23's top-k masks padded rows by the forward context's bound, no longer an argument."""
    forward_context(monkeypatch, padding_bound(bound))
    assert DEEPSEEK_V2_MOE(SimpleNamespace(), torch.zeros(4, 8)) is FallbackReason.OUT_OF_CONTRACT
    assert moe_checks == ([] if masked else [True])


def test_a_deepseek_v2_moe_whose_output_sum_is_left_stays_on_sglang(moe_checks):
    """sglang 0.5.23's leave_output_sum: a later step sums the experts' output, the op's sum."""
    assert (
        DEEPSEEK_V2_MOE(SimpleNamespace(), torch.zeros(4, 8), leave_output_sum=True)
        is FallbackReason.OUT_OF_CONTRACT
    )
    assert moe_checks == []


@pytest.mark.parametrize(
    ("context", "masked"),
    [
        (padding_bound(None), False),
        (padding_bound(torch.tensor([3])), True),
        # 0.5.22's ForwardContext holds only the attention backend, and its top-k masks no rows
        (SimpleNamespace(attn_backend=None), False),
    ],
    ids=["no_padding", "padded_rows", "sglang_0_5_22"],
)
def test_a_qwen3_moe_whose_padded_rows_sglang_masks_stays_on_sglang(monkeypatch, context, masked):
    """sglang 0.5.23's top-k masks padded rows by the forward context's bound, a bound 0.5.22's
    Qwen3-MoE forward_normal never passed it."""
    reached = []
    monkeypatch.setattr(qwen3_moe.moe_blocks, "runtime_falls_back", lambda: reached.append(True) or True)
    monkeypatch.setattr(qwen3_moe, "qwen3_moe_fp8_moe", lambda **_: pytest.fail("an op was asked"))
    forward_context(monkeypatch, context)
    assert QWEN3_MOE(SimpleNamespace(), torch.zeros(4, 8)) is FallbackReason.OUT_OF_CONTRACT
    assert reached == ([] if masked else [True])


@pytest.mark.parametrize("api", [qwen3_5, qwen3_next], ids=["qwen3_5", "qwen3_next"])
def test_a_dp_relabeled_decode_stays_on_sglang(api):
    """sglang 0.5.23 relabels a decode batch a one-token extend under DP attention."""
    batch = SimpleNamespace(forward_mode="extend", logical_forward_mode="decode")
    assert GDN[api](SimpleNamespace(), torch.zeros(4, 8), batch) is FallbackReason.OUT_OF_CONTRACT


@pytest.mark.parametrize(
    ("loaded", "pad"), [({}, 0), ({"intermediate_pad": None}, 0), ({"intermediate_pad": 128}, 128)]
)
def test_mxfp4_router_experts_take_the_padding_sglangs_loader_added(monkeypatch, loaded, pad):
    """sglang 0.5.23's Quark MXFP4 loader pads the experts' intermediate size to aiter's alignment
    and keeps the pad on the experts, for aiter to skip; experts loaded without one have none."""
    module = ModuleType("sglang.srt.runtime_context")
    module.get_parallel = lambda: SimpleNamespace(moe_ep_size=1)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    for check in ("runtime_falls_back", "topk_falls_back", "experts_fall_back"):
        monkeypatch.setattr(qwen2_moe.moe_blocks, check, lambda *args, **kwargs: False)
    calls = []
    monkeypatch.setattr(qwen2_moe, "qwen2_moe_mxfp4_router_experts", lambda **call: calls.append(call))
    weight = torch.zeros(1)
    experts = SimpleNamespace(
        scheme=type("QuarkW4A4MXFp4MoE", (), {})(),
        w13_weight=weight,
        w13_weight_scale=weight,
        w2_weight=weight,
        w2_weight_scale=weight,
        **loaded,
    )
    block = SimpleNamespace(
        experts=experts,
        topk=SimpleNamespace(topk_config=SimpleNamespace(top_k=10)),
        gate=SimpleNamespace(weight=weight),
        shared_expert_gate=SimpleNamespace(weight=weight),
        num_fused_shared_experts=1,
    )
    QWEN2_ROUTER_EXPERTS(block, torch.zeros(4, 8))
    (call,) = calls
    assert call["intermediate_pad"] == pad and call["topk"] == 10


class MlaAttention:
    """A Kimi-K3 MLA attention stand-in: the gate input and gate stream sglang's forward sets on it."""


def test_an_mla_attention_gates_once_by_the_gate_its_front_handed():
    """The output gate the layer's MLA front handed with its query is the gate the attention's o_proj wrapper takes:
    that tensor, once. A second call, another gate input or another attention gets sglang's g_proj."""
    attention, other, gate = MlaAttention(), MlaAttention(), torch.ones(8, 16)
    kimi_k3.hand_mla_front(attention, torch.zeros(8, 3, 5), gate)
    assert MLA_OUTPUT_GATE(other, gate) is FallbackReason.OUT_OF_CONTRACT
    assert MLA_OUTPUT_GATE(attention, gate) is gate
    assert MLA_OUTPUT_GATE(attention, gate) is FallbackReason.OUT_OF_CONTRACT
    kimi_k3.hand_mla_front(attention, torch.zeros(8, 3, 5), gate)
    assert MLA_OUTPUT_GATE(attention, torch.ones(8, 16)) is FallbackReason.OUT_OF_CONTRACT


class AiterBackend:
    """An aiter attention backend stand-in: a DCP target verify's metadata on the asm cp round-robin kernel."""

    def __init__(self):
        self.forward_metadata = SimpleNamespace(use_asm_cprr_verify=True, local_kv_lens=torch.ones(8))


def test_a_dcp_target_verify_masks_its_empty_shards_where_no_exchange_takes_them():
    """The backend's DCP target verify stays sglang's, its masking of the empty shards included, on any call the
    Kimi-K3 verify tail has not handed to kimi_k3_dcp_verify_exchange (which masks them as it pushes them)."""
    assert (
        DCP_VERIFY(AiterBackend(), torch.zeros(8, 128, 576), None, None, None)
        is FallbackReason.OUT_OF_CONTRACT
    )


CPU = torch.device("cpu")


@pytest.fixture
def tail_ranks(monkeypatch):
    """Kimi-K3's MoE tail collectives on this rank, one watched group whose health words are on the CPU, beside the
    other ranks' votes (the TP group's CPU all-reduce takes the max of them all): this rank's group and the others'
    votes."""
    others = [0]

    def all_reduce(vote, op, group):
        assert group == "tp cpu group" and op == torch.distributed.ReduceOp.MAX
        vote.copy_(torch.clamp(vote, min=max(others)))

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    monkeypatch.setattr(failstop, "WATCHES", {})
    group = SimpleNamespace(health=torch.zeros(4, dtype=torch.int32))
    failstop.watch(group, CPU)
    return group, others


def test_kimi_k3_s_tail_collectives_run_on_while_no_rank_s_wait_gave_up(tail_ranks):
    for _ in range(3):
        failstop.check(CPU, "tp cpu group")


def test_kimi_k3_s_tail_collectives_stop_the_rank_whose_wait_gave_up_a_call_on(tail_ranks):
    """The rank's FAILED word, copied behind a call's launches, is voted on at the next call."""
    group, _ = tail_ranks
    group.health[0] = 1
    failstop.check(CPU, "tp cpu group")
    with pytest.raises(RuntimeError, match="FAILED word is set"):
        failstop.check(CPU, "tp cpu group")


def test_kimi_k3_s_tail_collectives_stop_every_rank_where_another_rank_s_wait_gave_up(tail_ranks):
    """A rank whose own word is clear raises at the same call as the rank whose word is set: alone, it would wait
    in its next collective for the stopped one."""
    _, others = tail_ranks
    failstop.check(CPU, "tp cpu group")
    others.append(1)
    with pytest.raises(RuntimeError, match="stopping every rank"):
        failstop.check(CPU, "tp cpu group")


def test_kimi_k3_s_tail_collectives_without_a_watched_group_vote_on_nothing(monkeypatch):
    monkeypatch.setattr(failstop, "WATCHES", {})
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_, **__: pytest.fail("a vote was taken"))
    failstop.check(CPU, "tp cpu group")
