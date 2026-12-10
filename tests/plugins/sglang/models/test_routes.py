# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the model routes leave to sglang before asking an op, and the step one takes around sglang's
own call, on stand-ins of sglang 0.5.23 and 0.5.24 (and of 0.5.22's forward context, for a route that
declares both)."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.aiter import provider as aiter_provider
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.deepseek_v2 import api as deepseek_v2
from aklr.plugins.sglang.models.forward_mla_rocm import api as forward_mla_rocm
from aklr.plugins.sglang.models.kimi_k3 import api as kimi_k3
from aklr.plugins.sglang.models.qwen2_moe import api as qwen2_moe
from aklr.plugins.sglang.models.qwen3_5 import api as qwen3_5
from aklr.plugins.sglang.models.qwen3_moe import api as qwen3_moe
from aklr.plugins.sglang.models.qwen3_next import api as qwen3_next

ROUTES = {declared.target: declared.route for declared in hook.routes()}
DEEPSEEK_V2_MOE = ROUTES["sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_normal"]
QWEN2_ROUTER_EXPERTS = ROUTES["sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock._forward_router_experts"]
QWEN3_MOE = ROUTES["sglang.srt.models.qwen3_moe.Qwen3MoeSparseMoeBlock.forward_normal"]
SCHEDULER_LOOP = ROUTES["sglang.srt.managers.scheduler.Scheduler.run_event_loop"]
DECODE_CAPTURE = ROUTES["sglang.srt.model_executor.model_runner.ModelRunner.init_decode_cuda_graph"]
DCP_V_PROJECT = ROUTES[
    "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm"
    ".DeepseekMLARocmForwardMixin._dcp_project_partials"
]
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
    ("model", "mode", "captured", "stops"),
    [
        ("KimiK31ForConditionalGeneration", "1", True, True),
        ("KimiK3ForConditionalGeneration", "1", True, False),
        ("KimiK31ForConditionalGeneration", "capture", True, False),
        ("KimiK31ForConditionalGeneration", "0", True, False),
        ("KimiK31ForConditionalGeneration", "1", False, False),
    ],
    ids=["kimi_k31", "kimi_k3", "capture_mode", "aiter_plugin_off", "decode_graphs_disabled"],
)
def test_a_kimi_k31_scheduler_loop_starts_with_aiter_no_longer_asking_aklr(
    monkeypatch, model, mode, captured, stops
):
    """sglang 0.5.24 starts a scheduler's loop once its CUDA graphs are captured; the loop is sglang's. Where
    aiter is not asking AKLR at that point (off, or the capture mode), or the decode runs eager (no decode
    graphs captured), there is nothing to stop."""
    assert SCHEDULER_LOOP.__module__ == kimi_k3.__name__
    monkeypatch.setenv("AKLR_AITER_PLUGIN", mode)
    env.reset_cache()
    stopped = []
    monkeypatch.setattr(aiter_provider, "disable", lambda source: stopped.append(source) or True)
    runner = SimpleNamespace(model=type(model, (), {})(), decode_cuda_graph_captured=captured)
    scheduler = SimpleNamespace(tp_worker=SimpleNamespace(model_runner=runner))
    assert SCHEDULER_LOOP(lambda self: (self, "ran"), scheduler) == (scheduler, "ran")
    assert bool(stopped) is stops


def test_a_kimi_k31_decode_recapture_after_the_loop_asks_aklr_while_it_runs(monkeypatch):
    """A decode graph capture after the loop stopped aiter asking AKLR (a recapture, a role switch's) has
    aiter ask AKLR during the capture and stop again after it, also when the capture raises."""
    monkeypatch.setenv("AKLR_AITER_PLUGIN", "1")
    env.reset_cache()
    calls = []
    monkeypatch.setattr(aiter_provider, "disable", lambda source: calls.append("off") or True)
    monkeypatch.setattr(aiter_provider, "enable", lambda source: calls.append("on") or True)
    runner = SimpleNamespace(
        model=type("KimiK31ForConditionalGeneration", (), {})(), decode_cuda_graph_captured=True
    )
    SCHEDULER_LOOP(lambda self: None, SimpleNamespace(tp_worker=SimpleNamespace(model_runner=runner)))
    assert DECODE_CAPTURE(lambda self: calls.append("capture") or "graphs", runner) == "graphs"

    def fails(self):
        calls.append("capture")
        raise RuntimeError("capture failed")

    with pytest.raises(RuntimeError):
        DECODE_CAPTURE(fails, runner)
    assert calls == ["off", "on", "capture", "off", "on", "capture", "off"]


@pytest.mark.parametrize("capturing", [False, True], ids=["warm", "first_seen_in_a_capture"])
def test_a_dcp_value_projection_takes_the_replicas_rows_v_first(monkeypatch, capturing):
    """sglang holds a DCP replica (heads, 512, v) contiguous; the op takes its rows v first, a copy made once
    and not inside a CUDA graph capture."""
    asked = []

    class Op:
        def __call__(self, **operands):
            asked.append(operands)
            return "projected"

        def fallback_reason(self, **operands):
            probed.append(operands["w_vc"])
            return None

    probed = []
    monkeypatch.setattr(forward_mla_rocm, "mla_v_project", Op())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    attn = SimpleNamespace(w_vc_qrep=torch.randn(3, 512, 32, dtype=torch.bfloat16))
    partials = torch.zeros(4, 3, 512, dtype=torch.bfloat16)
    if capturing:
        assert DCP_V_PROJECT(attn, partials) is FallbackReason.NOT_WARMED
        return
    assert [DCP_V_PROJECT(attn, partials) for _ in range(3)] == ["projected"] * 3
    rows = asked[0]["w_vc"]
    assert all(call["w_vc"] is rows and call["attn_output"] is partials for call in asked)
    assert rows.is_contiguous() and torch.equal(rows, attn.w_vc_qrep.transpose(1, 2))
    # the probe before the copy: the replica itself, viewed (heads, v, 512), nothing allocated
    (probe,) = probed
    assert probe.shape == (3, 32, 512) and probe.data_ptr() == attn.w_vc_qrep.data_ptr()


def test_a_dcp_value_projection_off_a_replica_not_bf16_stays_on_sglang():
    attn = SimpleNamespace(w_vc_qrep=torch.zeros(3, 512, 32))
    assert DCP_V_PROJECT(attn, torch.zeros(4, 3, 512)) is FallbackReason.OUT_OF_CONTRACT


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
