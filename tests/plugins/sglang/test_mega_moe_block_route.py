# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""SGLang's DeepSeek-V4 MoE block on aiter's MegaMoE (forward_mega_moe, sglang 1.0.0) to AKLR's
deepseek_v4_mega_moe_block: where the route is hooked, what it hands the op, which calls stay with SGLang,
and that every rank of the group takes the same branch. SGLang's modules, the layer and the op are
stand-ins: the route leaves shapes and dtypes to the op's dispatcher."""

import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.mega_moe_flydsl import api
from aklr.plugins.sglang.layers.mega_moe_flydsl.contract import DEEPSEEK_V4_MEGA_MOE_BLOCK

TARGET = "sglang.srt.layers.moe.mega_moe_flydsl.forward_mega_moe"
(DECLARED,) = (declared for declared in hook.routes() if declared.target == TARGET)
ROUTE = DECLARED.route

HIDDEN, ROUTED, EP, INTER, TOPK, CAPACITY = 1024, 384, 8, 256, 6, 512
LOCAL = ROUTED // EP


class Op:
    """The op's api: records each call, returns ``result`` or ones in the input's shape."""

    def __init__(self, result=None):
        self.result, self.calls = result, []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.result is not None:
            return self.result
        return torch.ones_like(kwargs["hidden_states"])


class MegaMoe(ModuleType):
    """SGLang's mega_moe_flydsl adapter: the capacities, the step's choice and the mori setup."""

    def __init__(self):
        super().__init__("sglang.srt.layers.moe.mega_moe_flydsl")
        self._is_gfx1250, self.decode, self.selected, self.mori_inits = False, CAPACITY, CAPACITY, 0

    def _decode_mtpr(self):
        return self.decode

    def _select_mtpr(self, forward_batch):
        return self.selected

    def _ep_rank_world(self):
        return 3, EP

    def _ensure_mori_shmem(self):
        self.mori_inits += 1


class TopK:
    """sglang's TopK as the route reads it."""

    def __init__(self, num_token_non_padded, dispatch_info):
        self.enable_waterfill = False
        self.inputs = (num_token_non_padded, dispatch_info)
        self.topk_config = SimpleNamespace(
            top_k=TOPK,
            correction_bias=torch.zeros(ROUTED, dtype=torch.bfloat16),
            routed_scaling_factor=2.5,
            scoring_func="sqrtsoftplus",
            use_grouped_topk=False,
            custom_routing_function=None,
            num_shared_topk_slots=0,
            renormalize=True,
            sqrtsoftplus_log1p=False,
            fused_gate_packed_ids=False,
            output_format="standard",
            allow_routed_experts_capture=False,
        )

    def routing_inputs(self):
        return self.inputs


class Recorder:
    """sglang's expert distribution recorder that records."""


def module(name, **attributes):
    stub = ModuleType(name)
    stub.__dict__.update(attributes)
    return stub


def block_scales(n, k):
    """A 128 x 128 block-fp8 linear's power-of-two scales as sglang holds them, and their exponents."""
    gen = torch.Generator().manual_seed(n + k)
    exponents = torch.randint(118, 128, (n // 128, k // 128), generator=gen)
    return exponents, torch.exp2(exponents.float() - 127)


def fp8_linear(n, k):
    """sglang's (16, 16)-shuffled block-fp8 linear on gfx950."""
    return SimpleNamespace(
        weight=torch.zeros(n, k, dtype=torch.float8_e4m3fn),
        weight_scale_inv=block_scales(n, k)[1],
        aiter_bpreshuffled=True,
    )


def per_1x32(exponents):
    """Block exponents as one e8m0 byte per 1 x 32 group: each covers 128 rows and 4 groups."""
    return exponents.to(torch.uint8).repeat_interleave(128, 0).repeat_interleave(4, 1)


def layer(num_token_non_padded=None, dispatch_info=None):
    """A DeepSeek-V4 MoE layer under MegaMoE as the route reads it."""
    gen = torch.Generator().manual_seed(7)
    experts = SimpleNamespace(num_experts=ROUTED)
    experts.__dict__.update(
        _mega_moe_weights_built=True,
        _mega_w1=torch.zeros(LOCAL, 2 * INTER, HIDDEN // 2, dtype=torch.uint8),
        _mega_w1_scale=torch.full((LOCAL * 2 * INTER, HIDDEN // 32), 127, dtype=torch.uint8),
        _mega_w2=torch.zeros(LOCAL, HIDDEN, INTER // 2, dtype=torch.uint8),
        _mega_w2_scale=torch.full((LOCAL * HIDDEN, INTER // 32), 127, dtype=torch.uint8),
    )
    return SimpleNamespace(
        is_hash=False,
        num_fused_shared_experts=0,
        routed_scaling_factor_fused_in_topk=True,
        gate=SimpleNamespace(
            weight=torch.randn(ROUTED, HIDDEN, generator=gen).to(torch.bfloat16),
            is_deepseek_v4=True,
            e_score_correction_bias_vl=None,
        ),
        topk=TopK(num_token_non_padded, dispatch_info),
        experts=experts,
        shared_experts=SimpleNamespace(
            swiglu_limit=10.0, gate_up_proj=fp8_linear(2 * INTER, HIDDEN), down_proj=fp8_linear(HIDDEN, INTER)
        ),
        config=SimpleNamespace(swiglu_limit=10.0),
    )


@pytest.fixture
def sglang(monkeypatch):
    """The op replaced by a recording one; SGLang's modules the route reads as stand-ins of a DEP8
    DeepSeek-V4 server at a decode step: MegaMoE's adapter at the decode capacity, aiter's sqrtsoftplus
    top-k, EPLB remapping off, the MegaMoE prefill-only recorder; aiter's scale shuffle the identity."""
    op, mega = Op(), MegaMoe()
    state = SimpleNamespace(remapping=False, recorder=Recorder(), prefill_only=True)
    monkeypatch.setattr(api, "deepseek_v4_mega_moe_block", op)
    never = SimpleNamespace(get=lambda: False)
    stubs = [
        mega,
        module(
            "sglang.srt.environ",
            envs=SimpleNamespace(
                SGLANG_AMD_FLYDSL_MEGA_QUANT=SimpleNamespace(get=lambda: "a8w4"),
                SGLANG_SIMULATE_UNIFORM_EXPERTS=never,
                SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=never,
            ),
        ),
        module(
            "sglang.srt.layers.moe.topk",
            TopK=TopK,
            TopKOutputFormat=SimpleNamespace(STANDARD="standard"),
            is_expert_remapping_enabled=lambda: state.remapping,
            **{"_use_aiter": True},
        ),
        module(
            "sglang.srt.runtime_context",
            get_exec=lambda: SimpleNamespace(
                deterministic=SimpleNamespace(enable_deterministic_inference=False)
            ),
        ),
        module("sglang.srt.state_capturer.routed_experts", get_global_experts_capturer=lambda: None),
        module(
            "sglang.srt.eplb.expert_distribution",
            get_global_expert_distribution_recorder=lambda: state.recorder,
            megamoe_prefill_only_recorder_enabled=lambda: state.prefill_only,
            **{"_ExpertDistributionRecorderNoop": type("Noop", (), {})},
        ),
        module("aiter.ops.shuffle", shuffle_scale_a16w4=lambda scale, experts, gate_up: scale.clone()),
    ]
    for stub in stubs:
        monkeypatch.setitem(sys.modules, stub.__name__, stub)
    return SimpleNamespace(op=op, mega=mega, state=state, monkeypatch=monkeypatch)


def hidden(n_tokens):
    return torch.randn(n_tokens, HIDDEN, generator=torch.Generator().manual_seed(n_tokens)).to(torch.bfloat16)


def private(obj, name):
    """An attribute sglang names with a leading underscore."""
    return vars(obj)[name]


def test_the_route_is_hooked_on_sglang_1_0_0s_mega_moe_block():
    assert DECLARED.versions == ("1.0.0",) and not DECLARED.around


def test_the_route_takes_sglangs_parameters():
    """forward_mega_moe's signature on sglang 1.0.0; test_hook.py checks it on an installed SGLang."""
    positional = inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert [(p.name, p.kind, p.default) for p in inspect.signature(ROUTE).parameters.values()] == [
        ("moe", positional, inspect.Parameter.empty),
        ("hidden_states", positional, inspect.Parameter.empty),
        ("forward_batch", positional, None),
        ("input_ids_global", positional, None),
    ]


def test_a_decode_call_hands_the_layers_weights_to_the_op(sglang):
    moe, x = layer(torch.tensor(3, dtype=torch.int32)), hidden(5)
    out = ROUTE(moe, x, SimpleNamespace())
    (call,) = sglang.op.calls
    assert call["hidden_states"] is x and call["router_weight"] is moe.gate.weight
    assert call["correction_bias"] is moe.topk.topk_config.correction_bias
    assert call["w1"] is private(moe.experts, "_mega_w1")
    assert call["w2_scale"] is private(moe.experts, "_mega_w2_scale")
    assert call["shared_w1"] is moe.shared_experts.gate_up_proj.weight
    assert call["shared_w2"] is moe.shared_experts.down_proj.weight
    assert call["num_token_non_padded"] is moe.topk.inputs[0]
    assert torch.equal(call["dispatch_map"], torch.arange(ROUTED))
    assert (call["topk"], call["ep_size"], call["capacity"]) == (TOPK, EP, CAPACITY)
    assert (call["routed_scaling_factor"], call["swiglu_limit"]) == (2.5, 10.0)
    assert sglang.mega.mori_inits == 1
    assert out.shape == x.shape


def test_the_shared_experts_scales_are_its_block_scales_per_1x32(sglang):
    """Each 128 x 128 block scale, a power of two, as the e8m0 exponent of its 128 rows x 4 groups of 32
    (laid out by aiter's shuffle_scale_a16w4, here the identity); built once a linear."""
    moe = layer()
    ROUTE(moe, hidden(5), SimpleNamespace())
    ROUTE(moe, hidden(5), SimpleNamespace())
    first, second = sglang.op.calls
    assert torch.equal(first["shared_w1_scale"], per_1x32(block_scales(2 * INTER, HIDDEN)[0]))
    assert torch.equal(first["shared_w2_scale"], per_1x32(block_scales(HIDDEN, INTER)[0]))
    assert second["shared_w2_scale"] is first["shared_w2_scale"]


def test_the_shared_scales_are_the_contracts_layout(sglang):
    """With aiter's own shuffle, the route's scales are the contract's GateUpInterleavedScales of the
    block scales repeated per 1 x 32."""
    sglang.monkeypatch.delitem(sys.modules, "aiter.ops.shuffle")
    pytest.importorskip("aiter.ops.shuffle")
    layouts = DEEPSEEK_V4_MEGA_MOE_BLOCK.layout_variants.by_name["gate_up_interleaved"].layouts
    ROUTE(layer(), hidden(5), SimpleNamespace())
    (call,) = sglang.op.calls
    for name, shape in (("shared_w1_scale", (2 * INTER, HIDDEN)), ("shared_w2_scale", (HIDDEN, INTER))):
        logical = per_1x32(block_scales(*shape)[0])[None].view(torch.float8_e8m0fnu)
        assert torch.equal(call[name], layouts[name].encode(logical).view(torch.uint8))


def test_an_idle_rank_runs_one_padded_row(sglang):
    """A rank with no tokens still calls the op, as SGLang's idle ranks run MegaMoE on a dummy row: one
    row of ones that goes to no expert; nothing returns."""
    out = ROUTE(layer(), hidden(0), SimpleNamespace())
    (call,) = sglang.op.calls
    assert torch.equal(call["hidden_states"], torch.ones(1, HIDDEN, dtype=torch.bfloat16))
    assert call["num_token_non_padded"].dtype == torch.int32
    assert call["num_token_non_padded"].tolist() == [0]
    assert out.shape == (0, HIDDEN)


@pytest.mark.parametrize("given", [None, torch.tensor([5], dtype=torch.int64)])
def test_the_non_padded_rows_reach_the_op_as_int32(sglang, given):
    """One dtype on every rank, whether SGLang passes a count or not: the op's key holds the dtype."""
    ROUTE(layer(given), hidden(5), SimpleNamespace())
    (call,) = sglang.op.calls
    assert call["num_token_non_padded"].dtype == torch.int32
    assert call["num_token_non_padded"].tolist() == [5]


def test_the_static_eplb_map_reaches_the_op_under_remapping(sglang):
    sglang.state.remapping = True
    physical = torch.randperm(ROUTED)
    info = SimpleNamespace(
        ep_dispatch_algorithm="static", partial_logical_to_rank_dispatch_physical_map=physical
    )
    ROUTE(layer(dispatch_info=info), hidden(5), SimpleNamespace())
    (call,) = sglang.op.calls
    assert call["dispatch_map"] is physical


def test_prefill_and_a_single_capacity_stay_with_sglang(sglang):
    """Only the decode capacity: prefill's (SGLang's choice for the step), and a server running one
    capacity (no SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR), run SGLang's forward_mega_moe."""
    sglang.mega.selected = 16384
    assert ROUTE(layer(), hidden(5), SimpleNamespace()) is FallbackReason.OUT_OF_CONTRACT
    sglang.mega.decode = sglang.mega.selected = 0
    assert ROUTE(layer(), hidden(5), SimpleNamespace()) is FallbackReason.OUT_OF_CONTRACT
    assert not sglang.op.calls and not sglang.mega.mori_inits


def _hash_layer(sglang, moe):
    moe.is_hash = True


def _routed_scaling_outside_the_top_k(sglang, moe):
    moe.routed_scaling_factor_fused_in_topk = False


def _shared_expert_of_another_limit(sglang, moe):
    moe.shared_experts.swiglu_limit = 7.0


def _recorder_counting_decode_steps(sglang, moe):
    sglang.state.prefill_only = False


def _dynamic_eplb_dispatch(sglang, moe):
    sglang.state.remapping = True
    moe.topk.inputs = (None, SimpleNamespace(ep_dispatch_algorithm="dynamic"))


def _shared_scales_not_powers_of_two(sglang, moe):
    moe.shared_experts.down_proj.weight_scale_inv = torch.full((HIDDEN // 128, INTER // 128), 0.3)


def _shared_weight_not_shuffled(sglang, moe):
    moe.shared_experts.gate_up_proj.aiter_bpreshuffled = False


def _grouped_top_k(sglang, moe):
    moe.topk.topk_config.use_grouped_topk = True


@pytest.mark.parametrize(
    "change",
    [
        _hash_layer,
        _routed_scaling_outside_the_top_k,
        _shared_expert_of_another_limit,
        _recorder_counting_decode_steps,
        _dynamic_eplb_dispatch,
        _shared_scales_not_powers_of_two,
        _shared_weight_not_shuffled,
        _grouped_top_k,
    ],
    ids=lambda change: change.__name__.strip("_"),
)
def test_a_layer_the_op_does_not_take_stays_with_sglang(sglang, change):
    """Each a layer-wide or server-wide setting, the same on every rank."""
    moe = layer()
    change(sglang, moe)
    assert ROUTE(moe, hidden(5), SimpleNamespace()) is FallbackReason.OUT_OF_CONTRACT
    assert not sglang.op.calls


def test_the_ops_fallback_reaches_sglang(sglang):
    sglang.monkeypatch.setattr(api, "deepseek_v4_mega_moe_block", Op(FallbackReason.NO_WORKLOAD))
    assert ROUTE(layer(), hidden(5), SimpleNamespace()) is FallbackReason.NO_WORKLOAD


def test_every_rank_of_a_step_has_one_key(sglang):
    """The ranks exchange inside the op's launches, so a rank that fell back would leave its peers
    waiting: the calls of one step (any row count, an idle rank's) are one Point of the contract but
    for their rows, which the key leaves out (any_size), so the dispatch table serves all or none."""
    moe = layer()
    for n_tokens in (0, 1, 7, 140, 141, CAPACITY):
        moe.topk.inputs = (torch.tensor(max(n_tokens - 1, 0), dtype=torch.int64), None)
        ROUTE(moe, hidden(n_tokens), SimpleNamespace())
    codec = FastKeyCodec.from_contract(DEEPSEEK_V4_MEGA_MOE_BLOCK)
    key = FastKeyFnGenerator(codec, None).generate()
    keys = [key(call | {"out_dtype": None, "out": None}) for call in sglang.op.calls]
    assert None not in keys and len({codec.match_key(k) for k in keys}) == 1
    point = codec.to_point(keys[1])
    assert point.attrs == {"topk": TOPK, "ep_size": EP, "capacity": CAPACITY}
    assert point.axes["n_routed"] == ROUTED and point.axes["n_experts"] == LOCAL
