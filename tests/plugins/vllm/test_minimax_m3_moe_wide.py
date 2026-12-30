# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's MoE block past the decode glue's rows (``moe_wide_partial``, which the MoE half past the glue's rows
calls from ``M3Glue.moe_half``) on stand-ins of vLLM's module: the op's partial where it serves the call and takes the
layer; else, nothing launched, the reason."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.minimax_m3.moe_wide import api

HIDDEN, EXPERTS, INTER, ROWS = 64, 8, 32, 384


class _FlyDSLKernel:
    """vLLM's AiterFlyDSLMxfp8LinearKernel's stand-in."""


class _TopKBiasRouter:
    """vLLM's FusedTopKBiasRouter's stand-in."""

    def __init__(self, **changes):
        self.eplb_state, self.capture_fn, self.scoring_func = None, None, "sigmoid"
        self.renormalize, self.num_fused_shared_experts = True, 0
        self.__dict__.update(changes)


class _Op:
    """The op's stand-in: its serving verdict, and the calls it took."""

    def __init__(self, log, serving=None, value=None):
        self.log, self.verdict, self.value, self.calls = log, serving, value, []

    def serving(self, *args, **kwargs):
        return self.verdict or SimpleNamespace(kernel="k")

    def __call__(self, *args, **kwargs):
        self.log.append("op")
        self.calls.append((args, kwargs))
        return self.value if self.value is not None else torch.full_like(args[0], 3.0)


def _install(monkeypatch, modules):
    for name, attrs in modules.items():
        parts = name.split(".")
        for i in range(1, len(parts)):  # the parents, so that `from a.b import c` finds them
            parent = ".".join(parts[:i])
            if parent not in sys.modules or not isinstance(sys.modules[parent], ModuleType):
                monkeypatch.setitem(sys.modules, parent, ModuleType(parent))
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)


def _linear(rows, cols, prefix):
    return SimpleNamespace(
        weight=torch.zeros(rows, cols, dtype=torch.uint8),
        weight_scale=torch.zeros(rows, cols // 32, dtype=torch.uint8),
        quant_method=SimpleNamespace(kernel=_FlyDSLKernel()),
        prefix=prefix,
    )


def _weight(*shape):
    w = torch.zeros(*shape, dtype=torch.uint8)
    w.is_shuffled = True
    return w


@pytest.fixture
def vllm(monkeypatch):
    """vLLM's modules the route imports, and a MoE layer as vLLM 0.35 holds it: (layer, aiter_moe, log)."""
    log = []
    aiter_moe = SimpleNamespace(
        activation="swiglu",
        hidden_pad=0,
        intermediate_pad=0,
        swiglu_limit=7.0,
        w1=_weight(EXPERTS, 2 * INTER, HIDDEN // 2),
        w2=_weight(EXPERTS, HIDDEN, INTER // 2),
        w1_scale=torch.zeros(
            EXPERTS * 2 * INTER, HIDDEN // 32, dtype=torch.uint8
        ),  # the stock path's, flattened
        w2_scale=torch.zeros(EXPERTS, HIDDEN, INTER // 32, dtype=torch.uint8),
        inter_dim=INTER,
        topk=4,
    )

    def from_moe_module(moe):
        log.append("from_moe_module")
        if getattr(moe, "not_mxfp4", False):
            raise ValueError("routed experts run Other, not AITER MXFP4")
        return aiter_moe

    _install(
        monkeypatch,
        {
            "aiter": {"ActivationType": SimpleNamespace(Swiglu="swiglu")},
            "vllm.model_executor.kernels.linear.mxfp8.aiter": {"AiterFlyDSLMxfp8LinearKernel": _FlyDSLKernel},
            "vllm.models.minimax_m3.amd.glue.shared": {
                "swiglu_params": lambda mlp: (mlp.swiglu_alpha, mlp.swiglu_beta, mlp.swiglu_limit)
            },
            "vllm.models.minimax_m3.amd.glue.aiter_moe": {
                "AiterMoe": SimpleNamespace(from_moe_module=from_moe_module)
            },
            "vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router": {
                "FusedTopKBiasRouter": _TopKBiasRouter
            },
            "vllm.distributed": {
                # the all-reduce's stand-in: four ranks of the same rows
                "tensor_model_parallel_all_reduce": lambda x: log.append("all_reduce") or x * 4
            },
        },
    )
    mlp = SimpleNamespace(
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
        swiglu_limit=7.0,
        gate_up_proj=_linear(2 * INTER, HIDDEN, "shared_experts.gate_up_proj"),
        down_proj=_linear(HIDDEN, INTER, "shared_experts.down_proj"),
    )
    config = SimpleNamespace(
        use_ep=False, dp_size=1, is_sequence_parallel=False, pcp_size=1, skip_final_all_reduce=False
    )
    layer = SimpleNamespace(
        tp_size=4,
        routed_scaling_factor=2.0,
        shared_experts=mlp,
        gate=SimpleNamespace(weight=torch.zeros(EXPERTS, HIDDEN)),
        e_score_correction_bias=torch.zeros(EXPERTS),
        experts=SimpleNamespace(
            moe_config=config,
            router=_TopKBiasRouter(),
            routed_input_transform=None,
            routed_output_transform=None,
        ),
    )
    monkeypatch.setattr(api, "minimax_m3_moe_wide", _Op(log, serving=FallbackReason.NO_WORKLOAD))
    return layer, aiter_moe, log


def _serve(monkeypatch, log, serving=None, value=None):
    op = _Op(log, serving, value)
    monkeypatch.setattr(api, "minimax_m3_moe_wide", op)
    return op


def _prequant(rows):
    """The norm's MXFP8 copy of the rows, as vLLM hands it (uint8 scales)."""
    return SimpleNamespace(
        data=torch.zeros(rows, HIDDEN, dtype=torch.float8_e4m3fn),
        scale=torch.zeros(rows, HIDDEN // 32, dtype=torch.uint8),
    )


def _call(layer, rows=ROWS, prequant=True):
    return api.moe_wide_partial(
        layer, torch.ones(rows, HIDDEN, dtype=torch.bfloat16), _prequant(rows) if prequant else None
    )


def test_the_op_has_no_route_of_its_own_on_the_moe_modules_forward():
    """MiniMaxM3MoE.forward is the fused shared expert's MoE block route's (minimax_m3_mxfp4_moe): the op is reached
    from the MoE half past the glue's rows alone, on M3Glue.moe_half, which vLLM calls only where the glue serves the
    model, whose shared expert is not fused."""
    assert not [r for r in hook.routes() if r.route.__module__ == api.__name__]
    assert [r for r in hook.routes() if r.callee == "vllm.models.minimax_m3.amd.glue.runtime.M3Glue.moe_half"]


def test_where_the_op_serves_it_takes_the_block(vllm, monkeypatch):
    layer, aiter_moe, log = vllm
    op = _serve(monkeypatch, log)
    out = _call(layer)
    # the op's threes as they come: the caller all-reduces them
    assert log == ["from_moe_module", "op"] and torch.equal(out, torch.full((ROWS, HIDDEN), 3.0))
    ((args, kwargs),) = op.calls
    assert kwargs == {"topk": 4} and args[-2:] == (2.0, 7.0)
    # the rows, the norm's MXFP8 copy (its scales as e8m0), the router and its bias as vLLM holds them
    assert args[0].shape == (ROWS, HIDDEN) and args[1].dtype == torch.float8_e4m3fn
    assert args[2].dtype == torch.float8_e8m0fnu and args[2].shape == (ROWS, HIDDEN // 32)
    assert args[3] is layer.gate.weight and args[4] is layer.e_score_correction_bias
    # the routed experts as vLLM's aiter call takes them, the flattened scale as [experts, rows, blocks]
    assert args[5] is aiter_moe.w1 and args[6] is aiter_moe.w2
    assert args[7].shape == (EXPERTS, 2 * INTER, HIDDEN // 32) and args[8] is aiter_moe.w2_scale
    # the shared expert's preshuffled MXFP8 linears in place: views of their bytes in the contract's dtypes
    mlp = layer.shared_experts
    for arg, weight, dtype in zip(
        args[9:13],
        (
            mlp.gate_up_proj.weight,
            mlp.gate_up_proj.weight_scale,
            mlp.down_proj.weight,
            mlp.down_proj.weight_scale,
        ),
        (torch.float8_e4m3fn, torch.float8_e8m0fnu) * 2,
        strict=True,
    ):
        assert arg.dtype == dtype and arg.data_ptr() == weight.data_ptr() and arg.shape == weight.shape


@pytest.mark.parametrize("rows", [api.MIN_ROWS - 1, 128, api.MAX_ROWS + 1])
def test_rows_the_contract_does_not_cover_are_vllms_before_anything_launches(vllm, monkeypatch, rows):
    layer, _, log = vllm
    op = _serve(monkeypatch, log)
    assert _call(layer, rows) is FallbackReason.OUT_OF_CONTRACT
    assert op.calls == [] and log == []


def test_without_the_norms_mxfp8_copy_of_the_rows_the_block_is_vllms(vllm, monkeypatch):
    layer, _, log = vllm
    op = _serve(monkeypatch, log)
    assert _call(layer, prequant=False) is FallbackReason.OUT_OF_CONTRACT and op.calls == []


@pytest.mark.parametrize(
    "refusal",
    [
        {"serving": FallbackReason.NO_WORKLOAD},  # no schema at the width
        {"value": FallbackReason.NOT_QUALIFIED},  # served, then refused at the call
    ],
    ids=["not_serving", "fallback_at_the_call"],
)
def test_where_the_op_does_not_take_the_call_its_reason_goes_out_unreduced(vllm, monkeypatch, refusal):
    layer, _, log = vllm
    _serve(monkeypatch, log, **refusal)
    reason = _call(layer)
    assert isinstance(reason, FallbackReason) and "all_reduce" not in log


def test_the_partial_is_the_ops_rows_before_any_all_reduce(vllm, monkeypatch):
    layer, _, log = vllm  # four ranks: the route would all-reduce
    value = torch.full((ROWS, HIDDEN), 3.0)
    op = _serve(monkeypatch, log, value=value)
    rows = torch.ones(ROWS, HIDDEN, dtype=torch.bfloat16)
    partial = api.moe_wide_partial(layer, rows, _prequant(ROWS))
    # the op's out as it comes: no all-reduce, no view
    assert partial is value and log == ["from_moe_module", "op"]
    ((args, _),) = op.calls
    assert args[0] is rows


@pytest.mark.parametrize(
    "case",
    [
        ({"serving": FallbackReason.NO_WORKLOAD}, ROWS, True, FallbackReason.NO_WORKLOAD),
        ({"value": FallbackReason.NOT_QUALIFIED}, ROWS, True, FallbackReason.NOT_QUALIFIED),
        ({}, api.MAX_ROWS + 1, True, FallbackReason.OUT_OF_CONTRACT),
        ({}, ROWS, False, FallbackReason.OUT_OF_CONTRACT),
    ],
    ids=["not_serving", "fallback_at_the_call", "rows_outside", "no_mxfp8_copy"],
)
def test_the_partials_fallback_reason_goes_out_as_it_is(vllm, monkeypatch, case):
    layer, _, log = vllm
    refusal, rows, prequant, reason = case
    _serve(monkeypatch, log, **refusal)
    args = (torch.ones(rows, HIDDEN, dtype=torch.bfloat16), _prequant(rows) if prequant else None)
    assert api.moe_wide_partial(layer, *args) is reason and "all_reduce" not in log


def _no_shared(layer, aiter_moe):
    layer.shared_experts = None


def _alpha(layer, aiter_moe):
    layer.shared_experts.swiglu_alpha = 1.0


def _triton_down(layer, aiter_moe):
    layer.shared_experts.down_proj.quant_method = SimpleNamespace(kernel=object())


def _expert_parallel(layer, aiter_moe):
    layer.experts.moe_config.use_ep = True


def _deferred_all_reduce(layer, aiter_moe):
    layer.experts.moe_config.skip_final_all_reduce = True


def _capture(layer, aiter_moe):
    layer.experts.router.capture_fn = print


def _grouped_router(layer, aiter_moe):
    layer.experts.router = object()


def _softmax(layer, aiter_moe):
    layer.experts.router.scoring_func = "softmax"


def _scale(layer, aiter_moe):
    layer.routed_scaling_factor = 2.5


def _not_mxfp4(layer, aiter_moe):
    layer.not_mxfp4 = True


def _padded(layer, aiter_moe):
    aiter_moe.intermediate_pad = 128


def _unshuffled(layer, aiter_moe):
    aiter_moe.w2 = torch.zeros(1)


def _shared_wider(layer, aiter_moe):
    layer.shared_experts.down_proj = _linear(HIDDEN, 2 * INTER, "shared_experts.down_proj")


@pytest.mark.parametrize(
    "change",
    [
        _no_shared,
        _alpha,
        _triton_down,
        _expert_parallel,
        _deferred_all_reduce,
        _capture,
        _grouped_router,
        _softmax,
        _scale,
        _not_mxfp4,
        _padded,
        _unshuffled,
        _shared_wider,
    ],
)
def test_a_layer_the_op_does_not_take_is_vllms_before_anything_launches(vllm, monkeypatch, change):
    layer, aiter_moe, log = vllm
    op = _serve(monkeypatch, log)
    change(layer, aiter_moe)
    assert _call(layer) is FallbackReason.OUT_OF_CONTRACT
    assert op.calls == [] and "all_reduce" not in log


def test_a_layers_operands_are_read_once(vllm, monkeypatch):
    layer, _, log = vllm
    _serve(monkeypatch, log)
    _call(layer)
    _call(layer)
    assert log.count("from_moe_module") == 1 and log.count("op") == 2


def _point(rows):
    from aklr.core.contract.spec import PointSpec

    dtypes = dict.fromkeys(("hidden_states", "out"), "bfloat16") | {
        "x_q": "float8_e4m3fn",
        "x_scale": "float8_e8m0",
        "router_weight": "float32",
        "correction_bias": "float32",
        "w1": "float4_e2m1",
        "w2": "float4_e2m1",
        "w1_scale": "float8_e8m0",
        "w2_scale": "float8_e8m0",
        "shared_w1": "float8_e4m3fn",
        "shared_w1_scale": "float8_e8m0",
        "shared_w2": "float8_e4m3fn",
        "shared_w2_scale": "float8_e8m0",
    }
    return PointSpec(
        contract_id="minimax_m3_moe_wide@1.0",
        axes={"n_tokens": rows, "model_dim": 6144, "n_experts": 128, "inter_dim": 768},
        dtypes=dtypes,
        attrs={"topk": 4},
        layout_variant_name="shuffled_16x16",
    )


@pytest.mark.parametrize(("experts", "inside"), [(1, False), (3, False), (4, True), (128, True)])
def test_the_contract_takes_no_fewer_experts_than_a_rows_top_k(experts, inside):
    from aklr.plugins.vllm.models.minimax_m3.moe_wide.contract import MINIMAX_M3_MOE_WIDE

    point = _point(384)
    point = point.model_copy(update={"axes": {**point.axes, "n_experts": experts}})
    assert MINIMAX_M3_MOE_WIDE.domain.contains(point) is inside
