# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The held mHC boundary and the norm that runs it as one op, on stand-ins of sglang 0.5.23's mhc_boundary_hip."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.deepseek_v4_hc_boundary_norm import api

ROUTES = {declared.target: declared.route for declared in hook.routes()}
_HB = "sglang.kernels.ops.layernorm.mhc_boundary_hip"
BOUNDARY = ROUTES[f"{_HB}.hc_boundary_fused_deferred"]
NORM = ROUTES[f"{_HB}.rmsnorm_with_sinkhorn"]
M, H = 6, 128


class Mxfp8Activation(SimpleNamespace):
    def __init__(self, q, scale):
        super().__init__(q=q, scale=scale)


@pytest.fixture
def sglang(monkeypatch):
    """Stand-ins of the modules the routes import; ``launches`` records sglang's own launches."""
    launches = []

    class HcCoefficients:
        def __init__(
            self, part_mix, part_sq, hc_scale, hc_base, *, k, rms_eps, mix, hc_mult, num_slices, **_
        ):
            self.part_mix, self.part_sq, self.num_rows = part_mix, part_sq, part_sq.shape[1]
            self._pre = torch.empty(self.num_rows, hc_mult)
            self.materialized = False

        def materialize(self):
            if not self.materialized:
                self.materialized = True
                launches.append("reduce_sinkhorn")
                self._pre.fill_(3.0)

        @property
        def pre(self):
            self.materialize()
            return self._pre

    def partials(x, residual, post_in, comb_in, pre_prev, hc_fn, residual_out, y, *, hc_mult):
        launches.append(("boundary", residual_out, y))
        residual_out.fill_(1.0)
        y.fill_(2.0)
        return torch.zeros(H // 64, M, 24), torch.zeros(H // 64, M)

    hb = ModuleType(_HB)
    hb.__dict__.update({"HcCoefficients": HcCoefficients, "_hc_boundary_partials": partials})
    quant = ModuleType("sglang.kernels.ops.quantization.mxfp8_amd_gfx95")
    quant.Mxfp8Activation = Mxfp8Activation
    context = ModuleType("sglang.srt.runtime_context")
    context.get_exec = lambda: SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=False)
    )
    for module in (hb, quant, context):
        parent = module.__name__.rpartition(".")[0]
        while parent:
            package = sys.modules.get(parent)
            if package is None or not hasattr(package, "__path__"):
                package = ModuleType(parent)
                package.__path__ = []
                monkeypatch.setitem(sys.modules, parent, package)
            parent = parent.rpartition(".")[0]
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(sys.modules["sglang.kernels.ops.layernorm"], "mhc_boundary_hip", hb, raising=False)
    return launches


def boundary(x=True):
    """The route's call at a decode boundary with a pending post."""
    return BOUNDARY(
        torch.randn(M, H).bfloat16() if x else None,
        torch.randn(M, 4, H).bfloat16(),
        torch.rand(M, 4),
        torch.rand(M, 4, 4),
        torch.rand(M, 4),
        torch.randn(24, 4 * H),
        torch.rand(3),
        torch.randn(24),
        4,
        20,
        1e-20,
        1e-6,
    )


def sglangs_norm(launches):
    def orig(x, weight, eps, coefficients, *, emit_fp8=False, fake_quant=True):
        launches.append("norm")
        return "sglang", "sglang"

    return orig


def test_a_boundary_without_a_pending_post_stays_on_sglang(sglang):
    assert boundary(x=False) is FallbackReason.OUT_OF_CONTRACT
    assert sglang == []


def test_a_held_boundary_read_before_its_norm_runs_sglangs_launch_into_the_buffers_it_handed_out(sglang):
    residual_out, y, coefficients = boundary()
    assert sglang == [] and api.is_pending(coefficients)
    assert torch.equal(coefficients.pre, torch.full((M, 4), 3.0))
    assert [type(e) for e in sglang] == [tuple, str]
    _, launched_residual_out, launched_y = sglang[0]
    assert launched_residual_out is residual_out and launched_y is y
    assert torch.equal(y, torch.full((M, H), 2.0).bfloat16()) and not api.is_pending(coefficients)


def test_the_norm_of_a_held_boundary_runs_the_op_on_the_boundarys_buffers(sglang, monkeypatch):
    asked = {}

    def op(*args, **outputs):
        asked["args"], asked["outputs"] = args, outputs
        for name in ("pre_out", "post_out", "comb_out", "norm"):
            outputs[name].fill_(5.0)
        return tuple(outputs.values())

    monkeypatch.setattr(api, "deepseek_v4_hc_boundary_norm_mxfp8", op)
    residual_out, y, coefficients = boundary()
    weight = torch.ones(H).bfloat16()
    quant, norm = NORM(sglangs_norm(sglang), y, weight, 1e-20, coefficients, emit_fp8=True)
    assert sglang == []  # neither sglang launch ran
    assert asked["outputs"]["residual_out"] is residual_out and asked["outputs"]["y"] is y
    assert asked["args"][8] is weight and asked["args"][10] == 1e-20
    assert quant.q is asked["outputs"]["x_fp8"] and quant.scale is asked["outputs"]["x_scale"]
    assert norm is asked["outputs"]["norm"]
    assert coefficients.materialized and torch.equal(coefficients.pre, torch.full((M, 4), 5.0))
    assert sglang == []


@pytest.mark.parametrize(
    ("emit_fp8", "fake_quant", "op_result"),
    [(True, True, FallbackReason.NO_WORKLOAD), (False, True, None), (True, False, None)],
    ids=["op_declines", "fp8_grid", "no_quant"],
)
def test_any_other_norm_of_a_held_boundary_runs_sglangs_boundary_then_sglangs_norm(
    sglang, monkeypatch, emit_fp8, fake_quant, op_result
):
    def op(*args, **outputs):
        if op_result is None:
            pytest.fail("the op was asked")
        return op_result

    monkeypatch.setattr(api, "deepseek_v4_hc_boundary_norm_mxfp8", op)
    _, y, coefficients = boundary()
    out = NORM(
        sglangs_norm(sglang),
        y,
        torch.ones(H).bfloat16(),
        1e-20,
        coefficients,
        emit_fp8=emit_fp8,
        fake_quant=fake_quant,
    )
    assert out == ("sglang", "sglang")
    assert [e if isinstance(e, str) else e[0] for e in sglang] == ["boundary", "norm"]
    assert not api.is_pending(coefficients)


def test_the_norm_of_another_tensor_runs_sglangs_boundary_first(sglang, monkeypatch):
    monkeypatch.setattr(
        api, "deepseek_v4_hc_boundary_norm_mxfp8", lambda *a, **k: pytest.fail("the op was asked")
    )
    _, y, coefficients = boundary()
    NORM(sglangs_norm(sglang), y.clone(), torch.ones(H).bfloat16(), 1e-20, coefficients, emit_fp8=True)
    assert [e if isinstance(e, str) else e[0] for e in sglang] == ["boundary", "norm"]
