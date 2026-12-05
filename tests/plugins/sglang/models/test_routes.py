# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the model routes leave to sglang before asking an op, on stand-ins of sglang 0.5.23."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.deepseek_v2 import api as deepseek_v2
from aklr.plugins.sglang.models.qwen2_moe import api as qwen2_moe
from aklr.plugins.sglang.models.qwen3_5 import api as qwen3_5
from aklr.plugins.sglang.models.qwen3_moe import api as qwen3_moe
from aklr.plugins.sglang.models.qwen3_next import api as qwen3_next

ROUTES = {declared.target: declared.route for declared in hook.routes()}
DEEPSEEK_V2_MOE = ROUTES["sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_normal"]
QWEN2_ROUTER_EXPERTS = ROUTES["sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock._forward_router_experts"]
QWEN3_MOE = ROUTES["sglang.srt.models.qwen3_moe.Qwen3MoeSparseMoeBlock.forward_normal"]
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


def forward_context(monkeypatch, bound):
    """sglang's forward context, its MoE padding bound ``bound``."""
    module = ModuleType("sglang.srt.model_executor.forward_context")
    module.has_forward_context = lambda: True
    module.get_forward_context = lambda: SimpleNamespace(moe_num_token_non_padded=lambda: bound)
    monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.mark.parametrize(
    ("bound", "masked"), [(None, False), (torch.tensor([3]), True)], ids=["no_padding", "padded_rows"]
)
def test_a_deepseek_v2_moe_whose_padded_rows_sglang_masks_stays_on_sglang(
    monkeypatch, moe_checks, bound, masked
):
    """sglang 0.5.23's top-k masks padded rows by the forward context's bound, no longer an argument."""
    forward_context(monkeypatch, bound)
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
    ("bound", "masked"), [(None, False), (torch.tensor([3]), True)], ids=["no_padding", "padded_rows"]
)
def test_a_qwen3_moe_whose_padded_rows_sglang_masks_stays_on_sglang(monkeypatch, bound, masked):
    """sglang 0.5.23's top-k masks padded rows by the forward context's bound, a bound 0.5.22's
    Qwen3-MoE forward_normal never passed it."""
    reached = []
    monkeypatch.setattr(qwen3_moe.moe_blocks, "runtime_falls_back", lambda: reached.append(True) or True)
    monkeypatch.setattr(qwen3_moe, "qwen3_moe_fp8_moe", lambda **_: pytest.fail("an op was asked"))
    forward_context(monkeypatch, bound)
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


def _mxfp4_block(monkeypatch):
    module = ModuleType("sglang.srt.runtime_context")
    module.get_parallel = lambda: SimpleNamespace(moe_ep_size=1)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    for check in ("runtime_falls_back", "topk_falls_back", "experts_fall_back"):
        monkeypatch.setattr(qwen2_moe.moe_blocks, check, lambda *args, **kwargs: False)
    weight = torch.zeros(1)
    experts = SimpleNamespace(
        scheme=type("QuarkW4A4MXFp4MoE", (), {})(),
        w13_weight=weight,
        w13_weight_scale=weight,
        w2_weight=weight,
        w2_weight_scale=weight,
        intermediate_pad=128,
    )
    return SimpleNamespace(
        experts=experts,
        topk=SimpleNamespace(topk_config=SimpleNamespace(top_k=10)),
        gate=SimpleNamespace(weight=weight),
        shared_expert_gate=SimpleNamespace(weight=weight),
        num_fused_shared_experts=1,
    )


@pytest.mark.parametrize(
    ("verify", "prefill", "served"),
    [
        ("out", None, "verify"),
        (FallbackReason.NO_WORKLOAD, "out", "prefill"),
        (FallbackReason.NO_WORKLOAD, FallbackReason.OUT_OF_CONTRACT, FallbackReason.NO_WORKLOAD),
    ],
    ids=["verify_serves", "prefill_serves", "neither"],
)
def test_mxfp4_router_experts_take_a_prefill_chunk_the_verify_op_does_not(
    monkeypatch, verify, prefill, served
):
    """A token count no verify schema lists (a prefill chunk) goes to the prefill op with the same arguments; when
    neither op serves, the route returns the verify op's reason and sglang runs the block."""
    block = _mxfp4_block(monkeypatch)
    calls = []

    def op(name, result):
        def call(**kwargs):
            calls.append((name, kwargs))
            return result

        return call

    monkeypatch.setattr(qwen2_moe, "qwen2_moe_mxfp4_router_experts", op("verify", verify))
    monkeypatch.setattr(qwen2_moe, "qwen2_moe_mxfp4_router_experts_prefill", op("prefill", prefill))
    out = QWEN2_ROUTER_EXPERTS(block, torch.zeros(4, 8))
    assert out == (
        served if isinstance(served, FallbackReason) else {"verify": verify, "prefill": prefill}[served]
    )
    assert [name for name, _ in calls] == (["verify"] if served == "verify" else ["verify", "prefill"])
    assert all(kwargs == calls[0][1] for _, kwargs in calls)
