# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1's norm launch that hosts the pending mHC coefficients (sglang's rmsnorm_with_sinkhorn,
mhc_boundary_hip.py, sglang 1.0.0), below MIN_FUSED_NORM_ROWS rows as the decode's verify runs it: the norm and
the coefficients go to deepseek_v41_rmsnorm_sinkhorn, _fp8_grid or _mxfp8 by the outputs sglang's call asks for,
and come back as sglang's (quant, norm) with the coefficients materialized; materialized coefficients, a call
the op does not take and deterministic inference stay on sglang's launch."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.contract.registry import ContractRegistry
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.deepseek_v41 import api
from tests.plugins.sglang.cases import SMALL_POINTS

TARGET = "sglang.kernels.ops.layernorm.mhc_boundary_hip.rmsnorm_with_sinkhorn"
(DECLARED,) = (declared for declared in hook.routes() if declared.target == TARGET)
ROUTE = DECLARED.route
QUANT = "sglang.kernels.ops.quantization.mxfp8_amd_gfx95"
# DeepSeek-V4.1-Flash: hidden 5120, 4 copies, 24 mixing statistics, 80 slices of 64 columns
HIDDEN, HC, MIX, SLICES = 5120, 4, 24, 80
OPS = {
    "mxfp8": "deepseek_v41_rmsnorm_sinkhorn_mxfp8",
    "fp8_grid": "deepseek_v41_rmsnorm_sinkhorn_fp8_grid",
    "norm": "deepseek_v41_rmsnorm_sinkhorn",
}
# the outputs sglang's call asks for, by its emit_fp8 and fake_quant
MODES = {"mxfp8": {"emit_fp8": True}, "fp8_grid": {}, "norm": {"fake_quant": False}}


class Fp8GridActivation:
    def __init__(self, x):
        self.x = x


class Mxfp8Activation:
    def __init__(self, q, scale):
        self.q, self.scale = q, scale


@pytest.fixture
def sglang(monkeypatch):
    """sglang's activation wrappers and its deterministic-inference switch, off until a test turns it on."""
    state = SimpleNamespace(deterministic=False)
    quant = ModuleType(QUANT)
    quant.Fp8GridActivation, quant.Mxfp8Activation = Fp8GridActivation, Mxfp8Activation
    context = ModuleType("sglang.srt.runtime_context")
    context.get_exec = lambda: SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=state.deterministic)
    )
    for module in (quant, context):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return state


class Op:
    """One of the ops: records each call, returns ``result``, else its outputs as the api allocates them."""

    def __init__(self, mode):
        self.mode, self.calls, self.result = mode, [], None

    def __call__(self, x, weight, part_mix, part_sq, hc_scale, hc_base, **kwargs):
        self.calls.append(dict(x=x, weight=weight, part_mix=part_mix, part_sq=part_sq, **kwargs))
        self.calls[-1].update(hc_scale=hc_scale, hc_base=hc_base)
        if self.result is not None:
            return self.result
        rows = x.shape[0]
        normed = torch.empty_like(x)
        quant = {
            "mxfp8": (
                torch.empty(rows, HIDDEN, dtype=torch.float8_e4m3fn),
                torch.empty(rows, HIDDEN // 32, dtype=torch.uint8),
            ),
            "fp8_grid": (torch.empty_like(x),),
            "norm": (),
        }[self.mode]
        return normed, *quant, kwargs["pre"], kwargs["post"], kwargs["comb"]


@pytest.fixture
def ops(monkeypatch):
    ops = {mode: Op(mode) for mode in OPS}
    for mode, name in OPS.items():
        monkeypatch.setattr(api, name, ops[mode])
    return ops


class Orig:
    """sglang's own rmsnorm_with_sinkhorn: records each call, hosts the coefficients as sglang does."""

    def __init__(self):
        self.calls = []

    def __call__(self, x, weight, eps, coefficients, *, emit_fp8=False, fake_quant=True):
        self.calls.append((x, weight, eps, coefficients, emit_fp8, fake_quant))
        coefficients.materialized = True
        return "sglang's quant", "sglang's norm"


def coefficients(rows, *, materialized=False):
    """sglang's HcCoefficients of a boundary at ``rows`` rows, still pending unless ``materialized``; its pre /
    post / comb buffers, which sglang holds as private fields, also under ``buffers``."""
    buffers = {"pre": torch.empty(rows, HC), "post": torch.empty(rows, HC), "comb": torch.empty(rows, HC, HC)}
    return SimpleNamespace(
        buffers=buffers,
        part_mix=torch.zeros(SLICES, rows, MIX),
        part_sq=torch.ones(SLICES, rows),
        hc_scale=torch.ones(3),
        hc_base=torch.zeros(MIX),
        k=HC * HIDDEN,
        rms_eps=1e-6,
        mix=MIX,
        hc_mult=HC,
        num_slices=SLICES,
        sinkhorn_iters=20,
        hc_eps=1e-6,
        num_rows=rows,
        **{f"_{name}": buffer for name, buffer in buffers.items()},
        materialized=materialized,
    )


def norm_input(rows):
    return torch.randn(rows, HIDDEN, dtype=torch.bfloat16), torch.randn(HIDDEN, dtype=torch.bfloat16)


@pytest.mark.parametrize("mode", list(OPS))
@pytest.mark.parametrize("rows", [6, 288, api.MIN_FUSED_NORM_ROWS - 1])
def test_a_pending_boundarys_norm_launch_goes_to_the_op_for_the_outputs_sglang_asks_for(
    sglang, ops, mode, rows
):
    x, weight = norm_input(rows)
    c, orig = coefficients(rows), Orig()
    quant, norm = ROUTE(orig, x, weight, 1e-6, c, **MODES[mode])
    assert not orig.calls and all(not op.calls for m, op in ops.items() if m != mode)
    ((call,),) = [ops[mode].calls]
    assert call["x"] is x and call["weight"] is weight and call["eps"] == 1e-6
    assert call["part_mix"] is c.part_mix and call["part_sq"] is c.part_sq
    assert call["hc_scale"] is c.hc_scale and call["hc_base"] is c.hc_base
    assert (call["rms_eps"], call["hc_eps"], call["k"], call["sinkhorn_iters"]) == (
        1e-6,
        1e-6,
        HC * HIDDEN,
        20,
    )
    # the coefficients land where sglang's HcCoefficients holds them
    assert all(call[name] is buffer for name, buffer in c.buffers.items())
    assert c.materialized
    assert norm.shape == (rows, HIDDEN) and norm.dtype == torch.bfloat16
    if mode == "mxfp8":
        assert isinstance(quant, Mxfp8Activation)
        assert quant.q.dtype == torch.float8_e4m3fn and quant.scale.shape == (rows, HIDDEN // 32)
    elif mode == "fp8_grid":
        assert isinstance(quant, Fp8GridActivation) and quant.x.shape == (rows, HIDDEN)
    else:
        assert quant is None


@pytest.mark.parametrize("mode", list(OPS))
def test_the_ops_fallback_reason_leaves_the_launch_and_the_coefficients_to_sglang(sglang, ops, mode):
    ops[mode].result = FallbackReason.NO_WORKLOAD
    x, weight = norm_input(288)
    c, orig = coefficients(288), Orig()
    assert ROUTE(orig, x, weight, 1e-6, c, **MODES[mode]) == ("sglang's quant", "sglang's norm")
    ((_, _, _, hosted, emit_fp8, fake_quant),) = orig.calls
    assert hosted is c and (emit_fp8, fake_quant) == (
        MODES[mode].get("emit_fp8", False),
        MODES[mode].get("fake_quant", True),
    )


def test_materialized_coefficients_leave_the_plain_norm_to_sglang(sglang, ops):
    x, weight = norm_input(288)
    orig = Orig()
    assert ROUTE(orig, x, weight, 1e-6, coefficients(288, materialized=True)) == (
        "sglang's quant",
        "sglang's norm",
    )
    assert len(orig.calls) == 1 and not any(op.calls for op in ops.values())


def test_deterministic_inference_keeps_sglangs_launch(sglang, ops):
    """The op sums the slices in an order of its own, not sglang's."""
    sglang.deterministic = True
    x, weight = norm_input(288)
    orig = Orig()
    assert ROUTE(orig, x, weight, 1e-6, coefficients(288)) == ("sglang's quant", "sglang's norm")
    assert len(orig.calls) == 1 and not any(op.calls for op in ops.values())


def test_from_min_fused_norm_rows_the_coefficients_go_first_and_sglang_runs_the_norm(
    sglang, ops, monkeypatch
):
    rows = api.MIN_FUSED_NORM_ROWS
    sinkhorn = []
    monkeypatch.setattr(api, "deepseek_v41_hc_sinkhorn", lambda *a, **k: sinkhorn.append((a, k)))
    x, weight = norm_input(rows)
    c, orig = coefficients(rows), Orig()
    ROUTE(orig, x, weight, 1e-6, c)
    assert len(sinkhorn) == 1 and len(orig.calls) == 1
    assert not any(op.calls for op in ops.values())


@pytest.mark.parametrize("name", list(OPS.values()))
def test_each_op_has_a_small_point_inside_its_domain(name):
    contract = ContractRegistry.default().get(f"{name}@1.0")
    (point,) = [p for p in SMALL_POINTS if p.contract_id == contract.contract_id]
    contract.check_point(point)
    assert contract.domain.contains(point)
    assert {p.name for p in contract.api_params} >= {"x", "weight", "eps", "part_mix", "pre", "post", "comb"}
