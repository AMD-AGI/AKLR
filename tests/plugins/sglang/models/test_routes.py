# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the model routes leave to sglang before asking an op, on stand-ins of sglang 0.5.23 and, for
Kimi-K3.1, 0.5.24 (and of 0.5.22's forward context, for a route that declares both)."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.deepseek_v2 import api as deepseek_v2
from aklr.plugins.sglang.models.kimi_k3 import api as kimi_k3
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
K31_ROUTED_MOE = ROUTES["sglang.kernels.ops.moe.k3_a8w4_gfx950.k3_a8w4_moe"]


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


def k31_routed_moe_call(**changes):
    """k3_a8w4_moe's call on four tokens: the bf16 hidden states it sizes by, the routing, the experts' weights
    and scales as the uint8 it reads, and the input the front gathered in MXFP8 (a_mx)."""
    u8 = torch.uint8
    return {
        "hidden_states": torch.zeros(4, 256, dtype=torch.bfloat16),
        "topk_ids": torch.zeros(4, 16, dtype=torch.int32),
        "topk_weights": torch.zeros(4, 16),
        "w13": torch.zeros(6, 256, 128, dtype=u8),
        "w13_scale": torch.zeros(6 * 256, 8, dtype=u8),
        "w2": torch.zeros(6, 256, 64, dtype=u8),
        "w2_scale": torch.zeros(6 * 256, 4, dtype=u8),
        "beta": 4,
        "linear_beta": 25,
        "a_mx": (torch.zeros(4, 256, dtype=u8), torch.zeros(4, 8, dtype=u8)),
        **changes,
    }


@pytest.mark.parametrize("out", ["none", "contiguous", "row_strided"])
def test_kimi_k31_routed_experts_on_an_mxfp8_input_are_one_op(monkeypatch, out):
    """The op takes a_mx as e4m3 rows and e8m0 scales and the weights as shuffled MXFP4 with e8m0 scales, into
    sglang's output where it is dense; a row-strided output is filled from the op's own."""
    asked = []
    result = torch.ones(4, 256, dtype=torch.bfloat16)
    monkeypatch.setattr(kimi_k3, "kimi_k3_routed_moe_mxfp8", lambda **call: asked.append(call) or result)
    given = {
        "none": None,
        "contiguous": torch.zeros(4, 256, dtype=torch.bfloat16),
        "row_strided": torch.zeros(4, 300, dtype=torch.bfloat16)[:, :256],
    }[out]
    call = k31_routed_moe_call(out=given)
    returned = K31_ROUTED_MOE(**call)
    (op,) = asked
    assert op["a"].dtype == torch.float8_e4m3fn and op["a"].data_ptr() == call["a_mx"][0].data_ptr()
    assert (
        op["a_scale"].dtype == torch.float8_e8m0fnu and op["a_scale"].data_ptr() == call["a_mx"][1].data_ptr()
    )
    for name, source in (("w1", "w13"), ("w2", "w2")):
        assert op[name].dtype == torch.float4_e2m1fn_x2 and op[name].is_shuffled
        assert op[name].data_ptr() == call[source].data_ptr()
        assert op[f"{name}_scale"].dtype == torch.float8_e8m0fnu
        assert op[f"{name}_scale"].data_ptr() == call[f"{source}_scale"].data_ptr()
    assert op["topk_ids"] is call["topk_ids"] and op["topk_weights"] is call["topk_weights"]
    assert (op["beta"], op["linear_beta"], op["out_dtype"]) == (4.0, 25.0, torch.bfloat16)
    if out == "row_strided":
        assert op["out"] is None and returned is given and bool((given == 1).all())
    else:
        assert op["out"] is given and returned is result


@pytest.mark.parametrize(
    ("changes", "asks"),
    [({"a_mx": None}, False), ({"out": torch.zeros(4, 300, dtype=torch.bfloat16)[:, :256]}, True)],
    ids=["bf16_input", "the_op_declines"],
)
def test_kimi_k31_routed_experts_the_op_does_not_take_stay_on_sglang(monkeypatch, changes, asks):
    """A bf16 input, which the experts would quantize themselves, is sglang's, no op asked; where the op
    declines, its reason is returned and sglang's output left as it was."""
    asked = []
    declined = FallbackReason.NO_WORKLOAD
    monkeypatch.setattr(kimi_k3, "kimi_k3_routed_moe_mxfp8", lambda **call: asked.append(call) or declined)
    call = k31_routed_moe_call(**changes)
    assert K31_ROUTED_MOE(**call) is (declined if asks else FallbackReason.OUT_OF_CONTRACT)
    assert len(asked) == asks
    assert call.get("out") is None or not bool(call["out"].any())
