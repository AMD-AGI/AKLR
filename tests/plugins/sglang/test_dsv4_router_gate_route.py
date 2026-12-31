# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1's MoE router on stand-ins of sglang 1.0.0's ROCm path: which calls of
``deepseek_v2_hip_moe.forward_gate`` the routes hand to AKLR's ``deepseek_v4_router_gate`` (the router GEMM and the
top-k in one call), how ``TopK.forward_cuda`` then returns that routing as sglang's own, and which calls stay
sglang's."""

import sys
from collections import namedtuple
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.dsv4_router_gate import api
from aklr.plugins.sglang.models import moe_blocks

GATE = "sglang.srt.models.deepseek_common.amd.deepseek_v2_hip_moe.forward_gate"
TOPK = "sglang.srt.layers.moe.topk.TopK.forward_cuda"
(FORWARD_GATE,) = (declared.route for declared in hook.routes() if declared.target == GATE)
(FORWARD_CUDA,) = (declared.route for declared in hook.routes() if declared.target == TOPK)

# DeepSeek-V4.1-Flash's router shrunk in its hidden size: 384 experts, six routed and the fused shared one
ROWS, HIDDEN, EXPERTS, SLOTS = 16, 64, 384, 7
SPLIT_K_MAX, TINY_MAX = 8, 4  # the rows below which sglang's split-K and tiny router GEMMs take the call

Format = SimpleNamespace(STANDARD="standard", BYPASSED="bypassed")  # sglang's TopKOutputFormat
StandardTopKOutput = namedtuple("StandardTopKOutput", ["topk_weights", "topk_ids", "router_logits"])


class MoEGate:
    """sglang's MoEGate: the router weight and the rows its other GEMMs serve."""

    def __init__(self, dtype=torch.bfloat16):
        self.weight = torch.randn(EXPERTS, HIDDEN).to(dtype)
        self.rocm_router_max_tokens = SPLIT_K_MAX
        self.tiny_router_gemm_max_tokens = TINY_MAX


class TopK:
    """sglang's TopK as DeepSeek-V4.1's MoE holds it on ROCm: sqrtsoftplus over a correction bias, the shared
    expert fused as the last slot, STANDARD output, dispatched to forward_cuda."""

    def __init__(self, native=False, **config):
        self.native = native
        self.layer_id = 5
        self.is_torch_compile = False
        self._forward_method = None
        self.num_token_non_padded = torch.tensor([ROWS - 3], dtype=torch.int32)
        self.dispatch_info = None
        self.waterfilled = []
        self.topk_config = SimpleNamespace(
            top_k=SLOTS,
            num_shared_topk_slots=1,
            scoring_func="sqrtsoftplus",
            use_grouped_topk=False,
            torch_native=True,
            custom_routing_function=None,
            correction_bias=torch.randn(EXPERTS),
            routed_scaling_factor=2.5,
            renormalize=True,
            fused_shared_experts_scaling_factor=None,
            output_format=Format.STANDARD,
        )
        for name, value in config.items():
            setattr(self.topk_config, name, value)

    def forward_cuda(
        self,
        hidden_states,
        router_logits,
        *,
        num_token_non_padded=None,
        expert_location_dispatch_info=None,
        dynamic_expert_bias=None,
        router_logits_partials=None,
    ):
        raise AssertionError("sglang's own forward_cuda: the route's caller runs it")

    def forward_native(self, *args, **kwargs):
        raise AssertionError("sglang's own forward_native")

    def _resolve_forward_method(self):
        return self.forward_native if self.native else self.forward_cuda

    def _resolve_routing_inputs(self, num_token_non_padded, expert_location_dispatch_info):
        assert num_token_non_padded is None and expert_location_dispatch_info is None
        return self.num_token_non_padded, self.dispatch_info

    def _apply_waterfill(self, topk_output, num_tokens):
        self.waterfilled.append(num_tokens)
        return topk_output


class SymmetricMemory:
    """sglang's use_symmetric_memory: records its group and ``disabled``, and whether a block is inside it."""

    def __init__(self):
        self.entered, self.inside = [], False

    def __call__(self, group, disabled=False):
        self.entered.append((group, disabled))
        return self

    def __enter__(self):
        self.inside = True

    def __exit__(self, *exc):
        self.inside = False


class Op:
    """deepseek_v4_router_gate's api: writes a routing into the caller's outputs and returns them, or returns
    ``verdict`` (a FallbackReason); records what it was handed."""

    def __init__(self, verdict=None):
        self.verdict, self.calls = verdict, []

    def __call__(self, **call):
        self.calls.append(call)
        if self.verdict is not None:
            return self.verdict
        call["topk_weights"].fill_(0.5)
        call["topk_ids"].copy_(torch.arange(SLOTS, dtype=torch.int32).expand(ROWS, SLOTS))
        return call["topk_weights"], call["topk_ids"]


@pytest.fixture
def sglang(monkeypatch):
    """sglang 1.0.0's modules the routes read, TP4 without DP attention: ``is_allocation_symmetric()`` true, as
    sglang's ``not is_dp_attention_enabled() or is_dp_max_padding()`` is there; no EPLB, no forced backend."""
    symmetric = SymmetricMemory()
    captured, recorded = [], []
    topk = ModuleType("sglang.srt.layers.moe.topk")
    topk.__dict__.update(
        TopK=TopK,
        StandardTopKOutput=StandardTopKOutput,
        TopKOutputFormat=Format,
        _use_aiter=True,
        _is_hip=True,
        _skip_hip_pad_mask=False,
        has_per_rank_fused_shared_slots=lambda n_shared: False,
        is_expert_remapping_enabled=lambda: False,
        use_symmetric_memory=symmetric,
        get_parallel=lambda: SimpleNamespace(tp_group="tp group"),
        is_allocation_symmetric=lambda: True,
        capture_routed_experts_if_allowed=lambda config, layer_id, ids: captured.append((layer_id, ids)),
        get_global_expert_distribution_recorder=lambda: SimpleNamespace(
            on_select_experts=lambda topk_ids: recorded.append(topk_ids)
        ),
    )
    moe = ModuleType("sglang.srt.layers.moe")
    moe.topk = topk
    deepseek_v2 = ModuleType("sglang.srt.models.deepseek_v2")
    deepseek_v2.__dict__.update(_use_aiter=True, MoEGate=MoEGate)
    models = ModuleType("sglang.srt.models")
    models.deepseek_v2 = deepseek_v2
    fused_op = ModuleType("sglang.kernels.fused_op")
    fused_op.get_fused_op_backend = lambda: None
    for module in (topk, moe, deepseek_v2, models, fused_op):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(moe_blocks, "runtime_falls_back", lambda: False)
    op = Op()
    monkeypatch.setattr(api, "deepseek_v4_router_gate", op)
    api.clear_staged()
    yield SimpleNamespace(op=op, symmetric=symmetric, captured=captured, recorded=recorded, topk=topk)
    api.clear_staged()


def deepseek_moe(**config):
    """A DeepseekV2MoE of DeepSeek-V4.1 as forward_normal hands it to forward_gate."""
    return SimpleNamespace(is_hash=False, gate=MoEGate(), topk=TopK(**config))


def hidden(rows=ROWS):
    return torch.randn(rows, HIDDEN).to(torch.bfloat16)


def test_the_router_reaches_the_op_and_topk_returns_its_routing(sglang):
    moe, x = deepseek_moe(), hidden()

    logits, partials = FORWARD_GATE(moe, x, None, fused_gate=True)
    out = FORWARD_CUDA(moe.topk, x, logits)

    (call,) = sglang.op.calls
    assert call["hidden_states"] is x
    assert torch.equal(call["gate_weight"], moe.gate.weight)
    assert call["correction_bias"] is moe.topk.topk_config.correction_bias
    assert call["num_token_non_padded"] is moe.topk.num_token_non_padded
    assert (call["n_shared"], call["renormalize"]) == (1, True)
    assert (call["routed_scaling_factor"], call["shared_scale"]) == (2.5, 1.0)
    assert partials is None
    assert logits.shape == (ROWS, EXPERTS) and logits.dtype == torch.bfloat16
    assert out.topk_weights is call["topk_weights"] and out.topk_ids is call["topk_ids"]
    assert out.topk_ids.shape == (ROWS, SLOTS) and out.topk_ids.dtype == torch.int32
    assert out.topk_weights.dtype == torch.float32 and out.router_logits is logits
    # sglang's capturer and recorder see the routed columns, as select_experts hands them
    ((layer_id, captured),) = sglang.captured
    assert layer_id == 5 and torch.equal(captured, out.topk_ids[:, :-1])
    assert torch.equal(sglang.recorded[0], out.topk_ids[:, :-1])
    assert moe.topk.waterfilled == [ROWS]
    assert moe.topk.topk_config.torch_native is False


def test_the_routing_is_allocated_where_sglang_allocates_it_with_symmetric_memory_on(sglang, monkeypatch):
    """is_allocation_symmetric() is true without DP attention: the route serves, and allocates the outputs
    inside sglang's use_symmetric_memory, as forward_cuda allocates select_experts' outputs."""
    allocated, empty = [], torch.empty

    def recording_empty(*args, **kwargs):
        allocated.append(sglang.symmetric.inside)
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", recording_empty)
    moe = deepseek_moe()

    logits, _ = FORWARD_GATE(moe, hidden(), None, fused_gate=True)

    assert len(sglang.op.calls) == 1
    assert sglang.symmetric.entered == [("tp group", False)]
    assert allocated == [True, True]


def test_without_symmetric_allocation_the_context_is_disabled(sglang):
    sglang.topk.is_allocation_symmetric = lambda: False

    FORWARD_GATE(deepseek_moe(), hidden(), None, fused_gate=True)

    assert len(sglang.op.calls) == 1
    assert sglang.symmetric.entered == [("tp group", True)]


def test_without_padding_bound_the_op_gets_none(sglang):
    moe = deepseek_moe()
    moe.topk.num_token_non_padded = None

    FORWARD_GATE(moe, hidden(), None, fused_gate=True)

    assert sglang.op.calls[0]["num_token_non_padded"] is None


def test_an_op_that_declines_leaves_the_call_and_topk_to_sglang(sglang):
    sglang.op.verdict = FallbackReason.NO_SCHEMA
    moe, x = deepseek_moe(), hidden()

    assert FORWARD_GATE(moe, x, None, fused_gate=True) is FallbackReason.NO_SCHEMA
    logits = torch.zeros(ROWS, EXPERTS, dtype=torch.bfloat16)
    assert FORWARD_CUDA(moe.topk, x, logits) is FallbackReason.OUT_OF_CONTRACT
    assert sglang.captured == []


def test_topk_of_other_logits_stays_on_sglang_and_keeps_the_staged_routing(sglang):
    moe, x = deepseek_moe(), hidden()
    logits, _ = FORWARD_GATE(moe, x, None, fused_gate=True)

    other = torch.zeros(ROWS, EXPERTS, dtype=torch.bfloat16)
    assert FORWARD_CUDA(moe.topk, x, other) is FallbackReason.OUT_OF_CONTRACT
    assert FORWARD_CUDA(TopK(), x, logits) is FallbackReason.OUT_OF_CONTRACT
    out = FORWARD_CUDA(moe.topk, x, logits)

    assert out.router_logits is logits
    # taken once: a second call of the same logits is sglang's
    assert FORWARD_CUDA(moe.topk, x, logits) is FallbackReason.OUT_OF_CONTRACT


def test_a_staged_routing_with_other_topk_arguments_raises(sglang):
    """The logits the route returned are a stand-in no launch wrote: sglang cannot route them itself."""
    moe, x = deepseek_moe(), hidden()
    logits, _ = FORWARD_GATE(moe, x, None, fused_gate=True)

    with pytest.raises(RuntimeError, match="staged"):
        FORWARD_CUDA(moe.topk, x, logits, dynamic_expert_bias=torch.zeros(ROWS, EXPERTS))


@pytest.mark.parametrize(
    ("rows", "fused_gate", "moe", "modules"),
    [
        (ROWS, False, {}, {}),
        (ROWS, True, {"is_hash": True}, {}),
        (SPLIT_K_MAX, True, {}, {}),
        (TINY_MAX, True, {}, {}),
        (0, True, {}, {}),
        (ROWS, True, {"gate": MoEGate(torch.float32)}, {}),
        (ROWS, True, {"topk": TopK(output_format=Format.BYPASSED)}, {}),
        (ROWS, True, {"topk": TopK(scoring_func="sigmoid")}, {}),
        (ROWS, True, {"topk": TopK(num_shared_topk_slots=0)}, {}),
        (ROWS, True, {"topk": SimpleNamespace()}, {}),
        (ROWS, True, {"topk": TopK(native=True)}, {}),
        (ROWS, True, {}, {"sglang.kernels.fused_op": {"get_fused_op_backend": lambda: "torch"}}),
        (ROWS, True, {}, {"sglang.srt.layers.moe.topk": {"is_expert_remapping_enabled": lambda: True}}),
        (ROWS, True, {}, {"sglang.srt.models.deepseek_v2": {"_use_aiter": False}}),
    ],
    ids=[
        "vision-topk-reads-the-logits",
        "hash-moe",
        "split-k-router",
        "tiny-router-gemm",
        "no-rows",
        "fp32-router",
        "bypassed-output",
        "sigmoid-router",
        "no-fused-shared-expert",
        "not-sglangs-topk",
        "topk-dispatched-elsewhere",
        "forced-fused-op-backend",
        "expert-remapping",
        "aiter-off",
    ],
)
def test_other_calls_stay_on_sglang(sglang, rows, fused_gate, moe, modules):
    for name, attrs in modules.items():
        sys.modules[name].__dict__.update(attrs)
    call = deepseek_moe()
    for name, value in moe.items():
        setattr(call, name, value)

    assert FORWARD_GATE(call, hidden(rows), None, fused_gate=fused_gate) is FallbackReason.OUT_OF_CONTRACT
    assert sglang.op.calls == []


def test_expert_placement_stays_on_sglang(sglang):
    moe = deepseek_moe()
    moe.topk.dispatch_info = SimpleNamespace(ep_dispatch_algorithm="static")

    assert FORWARD_GATE(moe, hidden(), None, fused_gate=True) is FallbackReason.OUT_OF_CONTRACT
    assert sglang.op.calls == []


def test_a_runtime_that_keeps_moe_on_sglang_stays_there(sglang, monkeypatch):
    monkeypatch.setattr(moe_blocks, "runtime_falls_back", lambda: True)

    assert FORWARD_GATE(deepseek_moe(), hidden(), None, fused_gate=True) is FallbackReason.OUT_OF_CONTRACT
    assert sglang.op.calls == []
