# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1's mHC boundary taken together with the call that reduces its partials (sglang 1.0.0,
mhc_boundary_hip.py): the route on hc_boundary_fused_deferred hands sglang its residual_out and y buffers and
coefficients whose boundary is still pending; their materialize() (before the router) runs the boundary and the
coefficients as one deepseek_v41_hc_pair_*sinkhorn op, and the norm launch that hosts them (rmsnorm_with_sinkhorn,
before the attention, through models/deepseek_v41's route) one deepseek_v41_hc_pair_*rmsnorm* op. Where a pair op
does not take the call, and before anything reads the partials, the boundary runs as sglang runs it, then
sglang's second call, AKLR's routes on both included; with no kernel of a pair op, nothing is deferred."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.contract.registry import ContractRegistry
from aklr.core.runtime.dispatch import DispatcherRegistry, FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.deepseek_v41 import api as v41
from aklr.plugins.sglang.models.deepseek_v41_hc_pair import api
from tests.plugins.sglang.cases import SMALL_POINTS

HIP = "sglang.kernels.ops.layernorm.mhc_boundary_hip"
TARGET = f"{HIP}.hc_boundary_fused_deferred"
(DECLARED,) = (declared for declared in hook.routes() if declared.target == TARGET)
ROUTE = DECLARED.route
NORM_TARGET = f"{HIP}.rmsnorm_with_sinkhorn"
(NORM_ROUTE,) = (declared.route for declared in hook.routes() if declared.target == NORM_TARGET)
QUANT = "sglang.kernels.ops.quantization.mxfp8_amd_gfx95"
# DeepSeek-V4.1-Flash: hidden 5120, 4 copies, 24 mixing statistics; sglang slices the partials by 64 columns
HIDDEN, HC, MIX, SLICES = 5120, 4, 24, 80
SINKHORN_ITERS, RMS_EPS, HC_EPS = 20, 1e-6, 1e-6
# the outputs sglang's norm call asks for, by its emit_fp8 and fake_quant, and the pair op of each
MODES = {"mxfp8": {"emit_fp8": True}, "fp8_grid": {}, "norm": {"fake_quant": False}}
NORM_SUFFIX = {"mxfp8": "_mxfp8", "fp8_grid": "_fp8_grid", "norm": ""}


def op_name(second: str, has_post: bool) -> str:
    return f"deepseek_v41_hc_pair{'_post' if has_post else ''}_{second}"


SINKHORN_OPS = {has_post: op_name("sinkhorn", has_post) for has_post in (False, True)}
NORM_OPS = {
    (mode, has_post): op_name(f"rmsnorm{NORM_SUFFIX[mode]}", has_post)
    for mode in MODES
    for has_post in (False, True)
}
V41_NORM_OPS = {
    "mxfp8": "deepseek_v41_rmsnorm_sinkhorn_mxfp8",
    "fp8_grid": "deepseek_v41_rmsnorm_sinkhorn_fp8_grid",
    "norm": "deepseek_v41_rmsnorm_sinkhorn",
}


class Fp8GridActivation:
    def __init__(self, x):
        self.x = x


class Mxfp8Activation:
    def __init__(self, q, scale):
        self.q, self.scale = q, scale


class Sglang:
    """sglang's mhc_boundary_hip as these calls reach it: the boundary's launch, which writes y (and residual_out)
    and returns its partials, and the coefficients' launch alone, each recording its calls in ``log``; its
    HcCoefficients as sglang 1.0.0 writes it."""

    def __init__(self):
        self.log, self.deterministic = [], False
        module = ModuleType(HIP)
        # sglang's own names in its module
        vars(module).update(_is_hip=True, _hc_boundary_partials=self.boundary)
        module.hc_mix_reduce_sinkhorn_vec = self.sinkhorn
        module.HcCoefficients = self.coefficients_type(module)
        self.module = module

    def boundary(
        self, x, residual, post_in, comb_in, pre_prev, hc_fn, residual_out, y, *, hc_mult, prefill=None
    ):
        self.log.append(("boundary", dict(x=x, residual=residual, post_in=post_in, comb_in=comb_in)))
        self.log[-1][1].update(
            pre_prev=pre_prev, hc_fn=hc_fn, residual_out=residual_out, y=y, hc_mult=hc_mult
        )
        y.fill_(1)
        if residual_out is not None:
            residual_out.fill_(2)
        m = residual.shape[0]
        return torch.zeros(SLICES, m, MIX), torch.ones(SLICES, m)

    def sinkhorn(self, part_mix, part_sq, hc_scale, hc_base, pre, post, comb, **kwargs):
        self.log.append(("sinkhorn", dict(part_mix=part_mix, part_sq=part_sq, pre=pre, post=post, comb=comb)))
        self.log[-1][1].update(kwargs)

    @staticmethod
    def coefficients_type(module):
        class HcCoefficients:
            def __init__(
                self, part_mix, part_sq, hc_scale, hc_base, *, k, rms_eps, mix, hc_mult, num_slices,
                sinkhorn_iters, hc_eps,
            ):  # fmt: skip
                m = part_sq.shape[1]
                self.part_mix, self.part_sq = part_mix, part_sq
                self.hc_scale, self.hc_base = hc_scale.float().contiguous(), hc_base.float().contiguous()
                self.k, self.rms_eps, self.mix, self.hc_mult = k, rms_eps, mix, hc_mult
                self.num_slices, self.sinkhorn_iters, self.hc_eps, self.num_rows = (
                    num_slices,
                    sinkhorn_iters,
                    hc_eps,
                    m,
                )
                self._pre = torch.empty(m, hc_mult)
                self._post = torch.empty(m, hc_mult)
                self._comb = torch.empty(m, hc_mult, hc_mult)
                self.scratch = torch.empty((m, 32))
                self.materialized = m == 0

            def materialize(self):
                if self.materialized:
                    return
                self.materialized = True
                module.hc_mix_reduce_sinkhorn_vec(
                    self.part_mix, self.part_sq, self.hc_scale, self.hc_base, self._pre, self._post, self._comb,
                    k=self.k, rms_eps=self.rms_eps, mix=self.mix, hc_mult=self.hc_mult, num_slices=self.num_slices,
                    sinkhorn_iters=self.sinkhorn_iters, hc_eps=self.hc_eps,
                )  # fmt: skip

            @property
            def pre(self):
                self.materialize()
                return self._pre

            @property
            def post(self):
                self.materialize()
                return self._post

            @property
            def comb(self):
                self.materialize()
                return self._comb

            def tensors(self):
                return self.pre, self.post, self.comb

        return HcCoefficients

    def launches(self):
        return [name for name, _ in self.log]


@pytest.fixture
def sglang(monkeypatch):
    """sglang's boundary module, its activation wrappers and its deterministic-inference switch (off)."""
    state = Sglang()
    quant = ModuleType(QUANT)
    quant.Fp8GridActivation, quant.Mxfp8Activation = Fp8GridActivation, Mxfp8Activation
    context = ModuleType("sglang.srt.runtime_context")
    context.get_exec = lambda: SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=state.deterministic)
    )
    for module in (state.module, quant, context):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return state


class Op:
    """A pair op: records each call, returns ``result``, else its outputs as the dispatcher hands them back."""

    def __init__(self, name, log):
        self.name, self.log, self.calls, self.result = name, log, [], None

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        self.log.append((self.name, kwargs))
        if self.result is not None:
            return self.result
        rows = kwargs["residual"].shape[0]
        out = [kwargs["residual_out"]] if "_post" in self.name else []
        if "sinkhorn" in self.name:
            out.append(kwargs["y"])
        else:
            out.append(torch.empty(rows, HIDDEN, dtype=torch.bfloat16))
            if self.name.endswith("_mxfp8"):
                out += [torch.empty(rows, HIDDEN, dtype=torch.float8_e4m3fn), torch.empty(rows, HIDDEN // 32)]
            elif self.name.endswith("_fp8_grid"):
                out.append(torch.empty(rows, HIDDEN, dtype=torch.bfloat16))
        return (*out, kwargs["pre"], kwargs["post"], kwargs["comb"])


@pytest.fixture
def ops(monkeypatch, sglang):
    """The pair ops, each serving; each has a dispatch table, as with a kernel loaded."""
    ops = {name: Op(name, sglang.log) for name in (*SINKHORN_OPS.values(), *NORM_OPS.values())}
    for name, op in ops.items():
        monkeypatch.setattr(api, name, op)
    registry = DispatcherRegistry.default()
    for name in ops:
        dispatcher = registry.dispatcher(ContractRegistry.default().get(f"{name}@1.0"))
        monkeypatch.setattr(dispatcher, "table", object())
    return ops


@pytest.fixture
def v41_ops(monkeypatch, sglang):
    """models/deepseek_v41's single norm ops, recording their calls into sglang's log."""
    calls = {}
    for mode, name in V41_NORM_OPS.items():

        def op(x, weight, part_mix, part_sq, hc_scale, hc_base, _name=name, **kwargs):
            calls.setdefault(_name, []).append(dict(x=x, part_mix=part_mix, part_sq=part_sq, **kwargs))
            sglang.log.append((_name, kwargs))
            return FallbackReason.NO_WORKLOAD

        monkeypatch.setattr(v41, name, op)
    return calls


def boundary(rows=288, *, has_post=False):
    """sglang's arguments of hc_boundary_fused_deferred at a boundary of ``rows`` rows, with the previous sublayer's
    pending post or without."""
    post_in = torch.rand(rows, HC) if has_post else None
    return dict(
        x=torch.randn(rows, HIDDEN, dtype=torch.bfloat16) if has_post else None,
        residual=torch.randn(rows, HC, HIDDEN, dtype=torch.bfloat16),
        post_in=post_in,
        comb_in=torch.rand(rows, HC, HC) if has_post else None,
        pre_prev=torch.rand(rows, HC),
        hc_fn=torch.randn(MIX, HC * HIDDEN),
        hc_scale=torch.ones(3),
        hc_base=torch.zeros(MIX),
        hc_mult=HC,
        sinkhorn_iters=SINKHORN_ITERS,
        rms_eps=RMS_EPS,
        hc_eps=HC_EPS,
    )


def orig_norm(sglang):
    """sglang's own rmsnorm_with_sinkhorn: reads the coefficients' partials as its launch does."""

    def orig(x, weight, eps, coefficients, *, emit_fp8=False, fake_quant=True):
        sglang.log.append(("sglang norm", dict(x=x, part_mix=coefficients.part_mix)))
        coefficients.materialized = True
        return "sglang's quant", "sglang's norm"

    return orig


# --- the boundary -----------------------------------------------------------------------------------------------


def test_with_no_kernel_of_a_pair_op_the_boundary_stays_sglangs(sglang, monkeypatch):
    """No dispatch table of a pair op: nothing is deferred, the route costs a lookup."""
    monkeypatch.setattr(torch, "empty", lambda *a, **k: pytest.fail("allocated"))
    assert isinstance(ROUTE(**boundary()), FallbackReason)
    assert sglang.log == []


@pytest.mark.parametrize("has_post", [False, True])
def test_the_boundary_is_handed_on_pending_into_sglangs_buffers(sglang, ops, has_post):
    call = boundary(has_post=has_post)
    residual_out, y, c = ROUTE(**call)
    assert sglang.log == []
    assert y.shape == (288, HIDDEN) and y.dtype == torch.bfloat16
    if has_post:
        assert residual_out.shape == call["residual"].shape and residual_out.dtype == torch.bfloat16
    else:
        assert residual_out is None
    assert isinstance(c, sglang.module.HcCoefficients) and not c.materialized
    assert c.num_rows == 288 and c.k == HC * HIDDEN and (c.mix, c.hc_mult) == (MIX, HC)
    assert (c.sinkhorn_iters, c.rms_eps, c.hc_eps) == (SINKHORN_ITERS, RMS_EPS, HC_EPS)


@pytest.mark.parametrize(
    "change",
    [
        {"pre_prev": None},
        {"hc_mult": 8},
        {"residual": torch.randn(288, HIDDEN, HC, dtype=torch.bfloat16).transpose(1, 2)},
        {"residual": torch.empty(0, HC, HIDDEN, dtype=torch.bfloat16), "pre_prev": torch.empty(0, HC)},
    ],
    ids=["no collapse", "8 copies", "strided copies", "no rows"],
)
def test_a_boundary_the_pair_ops_do_not_take_stays_sglangs(sglang, ops, change):
    assert ROUTE(**{**boundary(), **change}) == FallbackReason.OUT_OF_CONTRACT
    assert sglang.log == []


def test_deterministic_inference_keeps_sglangs_boundary(sglang, ops):
    """The ops sum the columns in an order of their own, not sglang's."""
    sglang.deterministic = True
    assert ROUTE(**boundary()) == FallbackReason.OUT_OF_CONTRACT


# --- the coefficients alone (HcCoefficients.materialize, before the router) ---------------------------------------


@pytest.mark.parametrize("has_post", [False, True])
def test_materialize_runs_the_boundary_and_the_coefficients_as_one_op(sglang, ops, has_post):
    call = boundary(has_post=has_post)
    residual_out, y, c = ROUTE(**call)
    pre, post, comb = c.tensors()
    assert sglang.launches() == [SINKHORN_OPS[has_post]]
    (taken,) = ops[SINKHORN_OPS[has_post]].calls
    assert taken["residual"] is call["residual"] and taken["pre_prev"] is call["pre_prev"]
    assert taken["hc_fn"] is call["hc_fn"] and taken["y"] is y
    assert torch.equal(taken["hc_scale"], call["hc_scale"]) and torch.equal(taken["hc_base"], call["hc_base"])
    assert (taken["sinkhorn_iters"], taken["rms_eps"], taken["hc_eps"]) == (SINKHORN_ITERS, RMS_EPS, HC_EPS)
    if has_post:
        assert taken["x"] is call["x"] and taken["residual_out"] is residual_out
        assert torch.equal(taken["pending_post"], call["post_in"])
        assert torch.equal(taken["pending_comb"], call["comb_in"])
    assert taken["pre"] is pre and taken["post"] is post and taken["comb"] is comb
    assert c.materialized
    c.materialize()
    assert len(sglang.log) == 1


@pytest.mark.parametrize("has_post", [False, True])
def test_where_the_op_declines_the_boundary_then_the_coefficients_run_as_sglang_runs_them(
    sglang, ops, has_post
):
    ops[SINKHORN_OPS[has_post]].result = FallbackReason.NO_WORKLOAD
    call = boundary(has_post=has_post)
    residual_out, y, c = ROUTE(**call)
    c.materialize()
    assert sglang.launches() == [SINKHORN_OPS[has_post], "boundary", "sinkhorn"]
    launched = sglang.log[1][1]
    assert launched["residual"] is call["residual"] and launched["y"] is y and launched["hc_mult"] == HC
    assert launched["residual_out"] is residual_out and launched["hc_fn"] is call["hc_fn"]
    if has_post:
        assert launched["x"] is call["x"] and torch.equal(launched["post_in"], call["post_in"])
    else:
        assert launched["x"] is None and launched["post_in"] is None
    reduced = sglang.log[2][1]
    assert reduced["part_sq"].shape == (SLICES, 288) and reduced["num_slices"] == SLICES
    assert reduced["pre"] is c.pre and reduced["k"] == HC * HIDDEN
    assert torch.all(y == 1) and c.materialized


def test_reading_the_partials_first_runs_the_boundary_as_sglang_does(sglang, ops):
    _, y, c = ROUTE(**boundary())
    assert c.part_sq.shape == (SLICES, 288) and c.num_slices == SLICES
    assert c.part_mix.shape == (SLICES, 288, MIX)
    assert sglang.launches() == ["boundary"] and torch.all(y == 1)
    c.materialize()
    assert sglang.launches() == ["boundary", "sinkhorn"]


# --- the norm that hosts them (rmsnorm_with_sinkhorn, before the attention) -------------------------------------


@pytest.mark.parametrize("has_post", [False, True])
@pytest.mark.parametrize("mode", list(MODES))
def test_the_norm_launch_runs_the_boundary_and_the_norm_as_one_op(sglang, ops, v41_ops, mode, has_post):
    call = boundary(has_post=has_post)
    residual_out, y, c = ROUTE(**call)
    weight = torch.randn(HIDDEN, dtype=torch.bfloat16)
    quant, normed = NORM_ROUTE(orig_norm(sglang), y, weight, 1e-6, c, **MODES[mode])
    name = NORM_OPS[mode, has_post]
    assert sglang.launches() == [name]
    (taken,) = ops[name].calls
    assert taken["residual"] is call["residual"] and taken["weight"] is weight and taken["eps"] == 1e-6
    assert "y" not in taken and taken["pre"] is c.pre and taken["comb"] is c.comb
    if has_post:
        assert taken["residual_out"] is residual_out
    assert c.materialized
    assert normed.shape == (288, HIDDEN) and normed.dtype == torch.bfloat16
    if mode == "mxfp8":
        assert isinstance(quant, Mxfp8Activation) and quant.q.dtype == torch.float8_e4m3fn
    elif mode == "fp8_grid":
        assert isinstance(quant, Fp8GridActivation) and quant.x.shape == (288, HIDDEN)
    else:
        assert quant is None
    c.materialize()
    assert len(sglang.log) == 1


@pytest.mark.parametrize("mode", list(MODES))
def test_where_the_norm_op_declines_the_boundary_runs_then_the_single_norm_op_then_sglang(
    sglang, ops, v41_ops, mode
):
    ops[NORM_OPS[mode, False]].result = FallbackReason.NO_WORKLOAD
    _, y, c = ROUTE(**boundary())
    weight = torch.randn(HIDDEN, dtype=torch.bfloat16)
    assert NORM_ROUTE(orig_norm(sglang), y, weight, 1e-6, c, **MODES[mode]) == (
        "sglang's quant",
        "sglang's norm",
    )
    assert sglang.launches() == [NORM_OPS[mode, False], "boundary", V41_NORM_OPS[mode], "sglang norm"]
    (single,) = v41_ops[V41_NORM_OPS[mode]]
    assert single["x"] is y and single["part_sq"].shape == (SLICES, 288)
    assert sglang.log[-1][1]["part_mix"] is single["part_mix"]


def test_a_norm_of_other_rows_runs_the_boundary_first(sglang, ops, v41_ops):
    _, _, c = ROUTE(**boundary())
    other = torch.randn(288, HIDDEN, dtype=torch.bfloat16)
    NORM_ROUTE(orig_norm(sglang), other, torch.randn(HIDDEN, dtype=torch.bfloat16), 1e-6, c)
    assert sglang.launches()[:2] == ["boundary", V41_NORM_OPS["fp8_grid"]]
    assert not any(op.calls for op in ops.values())


def test_sglangs_own_coefficients_keep_models_deepseek_v41s_norm(sglang, ops, v41_ops):
    m = 288
    c = sglang.module.HcCoefficients(
        torch.zeros(SLICES, m, MIX), torch.ones(SLICES, m), torch.ones(3), torch.zeros(MIX), k=HC * HIDDEN,
        rms_eps=RMS_EPS, mix=MIX, hc_mult=HC, num_slices=SLICES, sinkhorn_iters=SINKHORN_ITERS, hc_eps=HC_EPS,
    )  # fmt: skip
    x = torch.randn(m, HIDDEN, dtype=torch.bfloat16)
    NORM_ROUTE(orig_norm(sglang), x, torch.randn(HIDDEN, dtype=torch.bfloat16), 1e-6, c)
    assert sglang.launches() == [V41_NORM_OPS["fp8_grid"], "sglang norm"]


# --- the contracts ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", [*SINKHORN_OPS.values(), *NORM_OPS.values()])
def test_each_pair_op_has_a_small_point_inside_its_domain(name):
    contract = ContractRegistry.default().get(f"{name}@1.0")
    (point,) = [p for p in SMALL_POINTS if p.contract_id == contract.contract_id]
    contract.check_point(point)
    assert contract.domain.contains(point)
    params = {p.name for p in contract.api_params}
    assert params >= {"residual", "pre_prev", "hc_fn", "hc_scale", "hc_base", "pre", "post", "comb"}
    assert ("x" in params) == ("_post" in name) and ("residual_out" in params) == ("_post" in name)
    assert ("y" in params) == ("sinkhorn" in name) and ("weight" in params) == ("rmsnorm" in name)
