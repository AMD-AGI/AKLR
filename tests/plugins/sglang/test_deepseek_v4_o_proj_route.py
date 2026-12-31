# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4's attention output projection on sglang 1.0.0's gfx950 path: MQALayer._project_wo_a's fused branch
(aiter's inverse_rope_group_quant, then the wo_a batched MXFP8 GEMM) and _project_wo_b's wo_b on aiter's MXFP8 GEMM
(sglang's quantization of the bf16 rows, then the GEMM), four launches, go to deepseek_v4_o_proj as one call. The
wo_a route hands a deferred projection on, which wo_b's fp8_hip.apply_dense turns into the op's call, so the linear's
all-reduce stays sglang's; every other branch, and a call the op declines, stays on sglang's code."""

import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.contract.registry import ContractRegistry
from aklr.core.contract.semantics import Preshuffle
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.deepseek_v4_o_proj import api
from tests.plugins.sglang.cases import SMALL_POINTS

WO_A_TARGET = "sglang.srt.models.deepseek_v4.MQALayer._project_wo_a"
WO_B_TARGET = "sglang.srt.layers.quantization.fp8_hip.apply_dense"
(WO_A,) = (declared for declared in hook.routes() if declared.target == WO_A_TARGET)
(WO_B,) = (declared for declared in hook.routes() if declared.target == WO_B_TARGET)
# DeepSeek-V4.1-Flash at TP4 shrunk: two heads of 512, two groups, rank 64, a 64-wide hidden; 6 rows
ROWS, HEADS, GROUPS, RANK, HIDDEN, POSITIONS = 6, 2, 2, 64, 64, 16
GROUP_DIM = HEADS * 512 // GROUPS


class MQALayer:
    """sglang's attention: an instance of this very class takes the op's branch."""

    def __init__(self, **attrs):
        self.__dict__.update(attrs)


class Ernie(MQALayer):
    """A subclass, as ERNIE 5.5's attention, whose own _project_wo_b reads the projection as a tensor."""


class Backend:
    """sglang's MXFP8 dense backend of a linear: aiter's unless told otherwise."""

    def __init__(self, aiter=True):
        self.aiter = aiter

    def is_gfx95(self):
        return True

    def is_gfx95_mxfp8_aiter(self):
        return self.aiter


def wo_b(*, shuffled=True):
    """wo_b as sglang 1.0.0 holds it on gfx950's aiter route: a RowParallelLinear of an fp8 [hidden, G * R] weight."""
    return SimpleNamespace(
        weight=torch.zeros(HIDDEN, GROUPS * RANK, dtype=torch.float8_e4m3fn),
        weight_scale_mx_e8m0=torch.zeros(HIDDEN // 32, GROUPS * RANK // 32, dtype=torch.uint8),
        mxfp8_aiter_preshuffled=shuffled,
        weight_scale_mx_flydsl=None,
        block_fp8_mxfp8_ready=True,
        bias=None,
        input_is_parallel=True,
        quant_method=SimpleNamespace(
            use_marlin=False, block_fp8_as_mxfp8=True, mxfp8_dense_backend=Backend()
        ),
    )


def wo_a(block=32):
    """wo_a after sglang's load: the fp8 [G * R, D] weight (shuffled at load for 32 x 32 blocks) and its uint8 e8m0
    scale per ``block`` x ``block``."""
    return SimpleNamespace(
        weight=torch.zeros(GROUPS * RANK, GROUP_DIM, dtype=torch.float8_e4m3fn),
        weight_scale_inv=torch.nn.Parameter(
            torch.zeros(GROUPS, RANK // block, GROUP_DIM // block, dtype=torch.uint8), requires_grad=False
        ),
    )


def layer(cls=MQALayer, **overrides):
    attrs = dict(
        wo_a_fp8=True, n_local_groups=GROUPS, o_lora_rank=RANK, wo_a=wo_a(), wo_b=wo_b(),
        freqs_cis=torch.zeros(POSITIONS, 32, dtype=torch.complex64),
    )  # fmt: skip
    attrs.update(overrides)
    return cls(**attrs)


@pytest.fixture
def sglang(monkeypatch):
    """sglang 1.0.0's modules the routes read, set to the branch the op takes; ``state`` changes them."""
    state = SimpleNamespace(
        hip=True, npu=False, fused=True, sp=False, deterministic=False, tables=[], wo_a=[],
        cos=torch.ones(POSITIONS, 32, dtype=torch.bfloat16), sin=torch.zeros(POSITIONS, 32, dtype=torch.bfloat16),
    )  # fmt: skip

    def freqs_cis_to_cos_sin(freqs_cis, dtype, device):
        state.tables.append((freqs_cis, dtype, device))
        return state.cos, state.sin

    def fused_invrope(o, positions, cos_cache, sin_cache, num_groups, weight, weight_scale):
        state.wo_a.append((o, positions, cos_cache, sin_cache, num_groups, weight, weight_scale))
        return torch.full((o.shape[0], num_groups, weight.shape[1]), 2.0, dtype=torch.bfloat16)

    model = ModuleType(api.MODEL)
    model.MQALayer = MQALayer
    # sglang's cache of its bf16 rotary tables, which the fused branch reads
    vars(model).update(_freqs_cis_to_cos_sin=freqs_cis_to_cos_sin)
    wo_a_fp8 = ModuleType("sglang.srt.models.deepseek_common.amd.deepseek_v4_wo_a_fp8")
    wo_a_fp8.is_wo_a_fp8_fused_invrope_supported = lambda: state.fused
    wo_a_fp8.apply_wo_a_fp8_mxscale_fused_invrope = fused_invrope
    utils = ModuleType("sglang.srt.utils")
    utils.is_hip, utils.is_npu = lambda: state.hip, lambda: state.npu
    context = ModuleType("sglang.srt.runtime_context")
    context.get_exec = lambda: SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=state.deterministic)
    )
    context.get_forward = lambda: SimpleNamespace(sp_active=state.sp)
    for module in (model, wo_a_fp8, utils, context):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return state


class Op:
    """deepseek_v4_o_proj: records each question and call; ``declines`` answers fallback_reason, ``result`` the call,
    else bf16 [rows, hidden]."""

    def __init__(self):
        self.asked, self.calls, self.declines, self.result = [], [], None, None

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.result is not None:
            return self.result
        return torch.ones(kwargs["x"].shape[0], kwargs["w_b"].shape[0], dtype=torch.bfloat16)

    def fallback_reason(self, **kwargs):
        self.asked.append(kwargs)
        return self.declines


@pytest.fixture
def op(monkeypatch):
    op = Op()
    monkeypatch.setattr(api, "deepseek_v4_o_proj", op)
    return op


def attention_output(rows=ROWS):
    return torch.zeros(rows, HEADS, 512, dtype=torch.bfloat16)


def wo_a_call(attn, *, o=None, wo_a_quant_freqs=None):
    """_project_wo_a's arguments as MQALayer.forward passes them in a decode / verify step."""
    return dict(
        self=attn,
        o=attention_output() if o is None else o,
        positions=torch.arange(ROWS, dtype=torch.int64),
        forward_batch=SimpleNamespace(),
        inv_rope=None,
        wo_a_quant_freqs=wo_a_quant_freqs,
    )


class Orig:
    """sglang's own apply_dense: records each call, returns bf16 [rows, hidden]."""

    def __init__(self):
        self.calls = []

    def __call__(self, method, layer, x, bias):
        self.calls.append((method, layer, x, bias))
        return torch.zeros(x.shape[0], HIDDEN, dtype=torch.bfloat16)


def test_the_routes_take_their_targets_parameters():
    assert list(inspect.signature(WO_A.route).parameters.items()) == list(
        inspect.signature(
            lambda self, o, *, positions, forward_batch, inv_rope, wo_a_quant_freqs: None
        ).parameters.items()
    )
    assert WO_A.versions == ("1.0.0",) and not WO_A.around
    assert list(inspect.signature(WO_B.route).parameters) == ["orig", "method", "layer", "x", "bias"]
    assert WO_B.versions == ("1.0.0",) and WO_B.around


def test_the_wo_a_route_asks_the_op_and_hands_wo_b_a_deferred_projection(sglang, op):
    attn = layer()
    args = wo_a_call(attn)
    deferred = WO_A.route(**args)
    # nothing launched yet: _project_wo_b passes what is not a tensor to wo_b as it is
    assert not isinstance(deferred, torch.Tensor) and op.calls == [] and sglang.wo_a == []
    ((asked,),) = [op.asked]
    assert asked["x"] is args["o"] and asked["positions"] is args["positions"]
    # the bf16 cos / sin tables sglang derives from its freqs_cis for this branch
    assert asked["cos"] is sglang.cos and asked["sin"] is sglang.sin
    assert sglang.tables == [(attn.freqs_cis, torch.bfloat16, args["o"].device)]
    # sglang's wo_a weight as [G, R, D], marked shuffled (sglang shuffled the 32 x 32-block weight at load)
    w_a = asked["w_a"]
    assert w_a.shape == (GROUPS, RANK, GROUP_DIM) and w_a.is_shuffled is True
    assert w_a.data_ptr() == attn.wo_a.weight.data_ptr() and not hasattr(attn.wo_a.weight, "is_shuffled")
    assert asked["w_a_scale"].dtype == torch.float8_e8m0fnu
    assert asked["w_a_scale"].data_ptr() == attn.wo_a.weight_scale_inv.data_ptr()
    assert asked["w_b"].is_shuffled is True and asked["w_b"].data_ptr() == attn.wo_b.weight.data_ptr()
    assert asked["w_b_scale"].dtype == torch.float8_e8m0fnu
    assert asked["w_b_scale"].data_ptr() == attn.wo_b.weight_scale_mx_e8m0.data_ptr()


def test_wo_bs_apply_dense_makes_the_deferred_projection_the_ops_one_call(sglang, op):
    attn = layer()
    deferred = WO_A.route(**wo_a_call(attn))
    orig = Orig()
    out = WO_B.route(orig, attn.wo_b.quant_method, attn.wo_b, deferred, None)
    ((got,),) = [op.calls]
    assert got == op.asked[0]
    assert out.shape == (ROWS, HIDDEN) and out.dtype == torch.bfloat16
    assert orig.calls == [] and sglang.wo_a == []


def test_a_row_major_wo_b_goes_as_sglangs_parameter(sglang, op):
    attn = layer(wo_b=wo_b(shuffled=False))
    WO_A.route(**wo_a_call(attn))
    ((asked,),) = [op.asked]
    assert asked["w_b"] is attn.wo_b.weight


def test_apply_dense_of_any_other_input_is_sglangs(sglang, op):
    attn, orig = layer(), Orig()
    x = torch.zeros(ROWS, GROUPS * RANK, dtype=torch.bfloat16)
    out = WO_B.route(orig, attn.wo_b.quant_method, attn.wo_b, x, None)
    ((method, linear, got, bias),) = orig.calls
    assert got is x and linear is attn.wo_b and bias is None and out.shape == (ROWS, HIDDEN)
    assert op.calls == [] and op.asked == []


def test_a_deferred_projection_the_op_then_declines_runs_sglangs_wo_a_and_wo_b(sglang, op):
    attn = layer()
    args = wo_a_call(attn)
    deferred = WO_A.route(**args)
    op.result = FallbackReason.NOT_WARMED
    orig = Orig()
    out = WO_B.route(orig, attn.wo_b.quant_method, attn.wo_b, deferred, None)
    # sglang's fused wo_a on its own arguments, then its wo_b on the flattened bf16 [rows, G * R]
    ((o, positions, cos, sin, groups, weight, scale),) = sglang.wo_a
    assert o is args["o"] and positions is args["positions"] and (cos, sin) == (sglang.cos, sglang.sin)
    assert groups == GROUPS and weight.shape == (GROUPS, RANK, GROUP_DIM)
    assert weight.data_ptr() == attn.wo_a.weight.data_ptr() and scale.dtype == torch.uint8
    ((_, linear, x, bias),) = orig.calls
    assert linear is attn.wo_b and x.shape == (ROWS, GROUPS * RANK) and bool((x == 2).all())
    assert out.shape == (ROWS, HIDDEN)


def test_the_ops_fallback_reason_leaves_the_call_to_sglang(sglang, op):
    op.declines = FallbackReason.NO_WORKLOAD
    assert WO_A.route(**wo_a_call(layer())) is FallbackReason.NO_WORKLOAD
    assert op.calls == [] and sglang.wo_a == []


def _not_aiter(attn):
    attn.wo_b.quant_method.mxfp8_dense_backend.aiter = False


def _bias(attn):
    attn.wo_b.bias = torch.zeros(HIDDEN)


def _flydsl(attn):
    attn.wo_b.weight_scale_mx_flydsl = torch.zeros(1)


def _split_input(attn):
    attn.wo_b.input_is_parallel = False


def _marlin(attn):
    attn.wo_b.quant_method.use_marlin = True


# sglang's other branches of _project_wo_a, and the configurations whose launches are not the op's
DECLINES = {
    "a_prequantized_decode_output": dict(call={"wo_a_quant_freqs": torch.zeros(1)}),
    "a_bf16_wo_a": dict(layer={"wo_a_fp8": False}),
    "no_fused_inverse_rope": dict(state={"fused": False}),
    "not_hip": dict(state={"hip": False}),
    "npu": dict(state={"npu": True}),
    "a_subclass": dict(cls=Ernie),
    # aiter's inverse_rope_group_quant aborts the process on a non-contiguous o
    "a_non_contiguous_output": dict(
        o=lambda: torch.zeros(ROWS, HEADS + 1, 512, dtype=torch.bfloat16)[:, :HEADS]
    ),
    "a_float_output": dict(o=lambda: torch.zeros(ROWS, HEADS, 512)),
    "no_rows": dict(o=lambda: attention_output(0)),
    "a_128_block_wo_a": dict(layer={"wo_a": wo_a(block=128)}),
    "wo_b_off_aiter": dict(edit=_not_aiter),
    "wo_b_on_marlin": dict(edit=_marlin),
    "a_bias": dict(edit=_bias),
    "flydsl_rows": dict(edit=_flydsl, o=lambda: attention_output(2048)),
    "an_input_wo_b_splits": dict(edit=_split_input),
    "sequence_parallel": dict(state={"sp": True}),
    "deterministic": dict(state={"deterministic": True}),
}


@pytest.mark.parametrize("case", list(DECLINES))
def test_another_branch_stays_on_sglang_before_any_launch(sglang, op, case):
    spec = DECLINES[case]
    for name, value in spec.get("state", {}).items():
        setattr(sglang, name, value)
    attn = layer(spec.get("cls", MQALayer), **spec.get("layer", {}))
    if "edit" in spec:
        spec["edit"](attn)
    o = spec["o"]() if "o" in spec else None
    assert WO_A.route(**wo_a_call(attn, o=o, **spec.get("call", {}))) is FallbackReason.OUT_OF_CONTRACT
    assert op.asked == [] and op.calls == [] and sglang.wo_a == []


def test_the_flydsl_kernel_below_its_rows_is_not_sglangs(sglang, op):
    attn = layer()
    _flydsl(attn)
    assert not isinstance(WO_A.route(**wo_a_call(attn)), FallbackReason)


def test_the_op_has_a_small_point_inside_its_domain():
    contract = ContractRegistry.default().get("deepseek_v4_o_proj@1.0")
    (point,) = [p for p in SMALL_POINTS if p.contract_id == contract.contract_id]
    contract.check_point(point)
    assert contract.domain.contains(point)
    assert contract.allocated_outputs == ("out",)
    variants = contract.layout_variants.by_name
    assert list(variants)[0] == "row_major" and point.layout_variant_name == "shuffled_16x16"
    assert variants["shuffled_16x16"].layouts == {
        "w_a": Preshuffle(tile=(16, 16)),
        "w_b": Preshuffle(tile=(16, 16)),
    }
