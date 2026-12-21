# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's prefill projections on ergo_attn_proj_prefill (CPU): the wo past ergo_attn_wo's 512 rows (the packed weight,
then the unpacked one, then vLLM's GEMM on it, each only where the one before is not served) and the shared expert's
down projection (vLLM's up projection and relu², the op on the stock linear's weight, vLLM's down projection where the
op is not served; vLLM's whole path where amd_kernels' MLP takes the rows or the linear is not a plain bf16 one)."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.contract.registry import ContractRegistry
from aklr.core.contract.spec import PointSpec
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.ergo import attn_proj_prefill, attn_wo
from aklr.plugins.vllm.models.ergo.attn_proj_prefill import api as proj_api
from aklr.plugins.vllm.models.ergo.attn_proj_prefill.contract import ERGO_ATTN_PROJ_PREFILL
from aklr.plugins.vllm.models.ergo.attn_wo import api as wo_api

(SHARED,) = (d.route for d in hook.routes() if d.route.__module__ == proj_api.__name__)
(WO,) = (d.route for d in hook.routes() if d.route.__module__ == wo_api.__name__)
assert attn_proj_prefill and attn_wo


class UnquantizedLinearMethod:  # stands in for vLLM's
    def apply(self, layer, x, bias=None):
        return ("vLLM's down", x)


class ErgoUnquantized(UnquantizedLinearMethod):  # a subclass a path may swap in
    pass


@pytest.fixture
def vllm(monkeypatch):
    """vLLM's modules the routes import: the linear method, the all-reduce, and the wo's unpacking and stock GEMM."""
    linear = types.ModuleType("vllm.model_executor.layers.linear")
    linear.UnquantizedLinearMethod = UnquantizedLinearMethod
    dist = types.ModuleType("vllm.distributed")
    dist.tensor_model_parallel_all_reduce = lambda t: ("reduced", t)
    akr = types.ModuleType("vllm.models.ergo.amd.akr_attention")
    vars(akr).update(
        {"_unpacked": lambda wp: ("unpacked", wp), "_stock_gemm": lambda a, w: ("vLLM's GEMM", a, w)}
    )
    for name, mod in {
        "vllm": types.ModuleType("vllm"),
        "vllm.model_executor": types.ModuleType("x"),
        "vllm.model_executor.layers": types.ModuleType("x"),
        "vllm.model_executor.layers.linear": linear,
        "vllm.distributed": dist,
        "vllm.models": types.ModuleType("x"),
        "vllm.models.ergo": types.ModuleType("x"),
        "vllm.models.ergo.amd": types.ModuleType("x"),
        "vllm.models.ergo.amd.akr_attention": akr,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)


def op(monkeypatch, module, served):
    """The op as ``module`` calls it: each call kept, served (a result) for the storages in ``served``."""
    calls = []

    def call(x, weight, *, storage="row_major", out=None):
        calls.append((storage, weight))
        return ("op", storage) if storage in served else FallbackReason.NO_SCHEMA

    monkeypatch.setattr(module, "ergo_attn_proj_prefill", call)
    return calls


def moe(method=UnquantizedLinearMethod, akr_serves=False, **weight_attrs):
    w = torch.zeros(8, 4, dtype=weight_attrs.pop("dtype", torch.bfloat16))
    for k, v in weight_attrs.items():
        setattr(w, k, v)
    ups = []

    def up(x):
        ups.append(x)
        return (x + 1, None)

    return SimpleNamespace(
        akr_shared=SimpleNamespace(serves=lambda x: akr_serves),
        shared_down_proj=SimpleNamespace(weight=w, bias=None, quant_method=method()),
        shared_up_proj=up,
        shared_act_fn=lambda t: t * 2,
    ), ups


@pytest.mark.parametrize("method", [UnquantizedLinearMethod, ErgoUnquantized])
def test_the_shared_down_goes_to_the_op_on_the_stock_weight(vllm, monkeypatch, method):
    calls = op(monkeypatch, proj_api, {"row_major"})
    layer, ups = moe(method)
    x = torch.ones(3, 4)
    assert SHARED(layer, x) == ("op", "row_major")
    assert calls == [("row_major", layer.shared_down_proj.weight)] and len(ups) == 1


def test_where_the_op_does_not_serve_vllms_down_runs_on_the_same_relu2(vllm, monkeypatch):
    op(monkeypatch, proj_api, set())
    layer, ups = moe()
    out = SHARED(layer, torch.ones(3, 4))
    assert out[0] == "vLLM's down" and torch.equal(out[1], (torch.ones(3, 4) + 1) * 2) and len(ups) == 1


@pytest.mark.parametrize(
    ("case", "kwargs"),
    [
        ("amd_kernels' MLP takes the rows", {"akr_serves": True}),
        ("another linear method", {"method": object}),
        ("a shuffled weight", {"is_shuffled": True}),
        ("a weight not in bf16", {"dtype": torch.float32}),
    ],
)
def test_vllms_whole_path_runs_where_the_route_does_not_take(vllm, monkeypatch, case, kwargs):
    calls = op(monkeypatch, proj_api, {"row_major"})
    layer, ups = moe(**kwargs)
    assert SHARED(layer, torch.ones(3, 4)) is FallbackReason.OUT_OF_CONTRACT, case
    assert not calls and not ups


def wo_layer(reduce=True):
    kernels = SimpleNamespace(wo_packed="packed wo", dual=False)
    layer = SimpleNamespace(wo=SimpleNamespace(reduce_results=reduce, tp_size=8))
    return kernels, layer


@pytest.mark.parametrize(
    ("served", "expect"),
    [
        ({"ergo_vllm", "row_major"}, ("op", "ergo_vllm")),
        ({"row_major"}, ("op", "row_major")),
        (set(), "vLLM's GEMM"),
    ],
)
def test_the_wo_past_512_rows_takes_the_packed_weight_then_the_unpacked_one_then_vllms_gemm(
    vllm, monkeypatch, served, expect
):
    calls = op(monkeypatch, wo_api, served)
    kernels, layer = wo_layer()
    a = torch.ones(513, 4)
    tag, out = WO(kernels, layer, a)
    assert tag == "reduced"
    if expect == "vLLM's GEMM":
        assert out[0] == "vLLM's GEMM" and out[2] == ("unpacked", "packed wo")
    else:
        assert out == expect
    assert calls[0] == ("ergo_vllm", "packed wo")
    assert all(c == ("row_major", ("unpacked", "packed wo")) for c in calls[1:])


def test_the_wo_up_to_512_rows_stays_on_ergo_attn_wo(vllm, monkeypatch):
    calls = op(monkeypatch, wo_api, {"ergo_vllm", "row_major"})
    monkeypatch.setattr(wo_api, "ergo_attn_wo", lambda a, w, storage: ("attn_wo", storage))
    kernels, layer = wo_layer()
    assert WO(kernels, layer, torch.ones(512, 4)) == ("reduced", ("attn_wo", "ergo_vllm")) and not calls


def _rows(n):
    return PointSpec(
        contract_id="ergo_attn_proj_prefill@1.0",
        axes={"n_rows": n, "in_features": 1024, "out_features": 8192},
        dtypes={"x": "bfloat16", "weight": "bfloat16", "out": "bfloat16"},
        attrs={},
        layout_variant_name="row_major",
    )


def test_the_contract_takes_rows_from_2107_where_its_impls_are_measured():
    # an any_size schema serves the contract's whole range once a workload qualifies: the range starts at the fewest
    # rows the committed impls measure, so 513-2106 stay on vLLM's GEMM
    domain = ERGO_ATTN_PROJ_PREFILL.domain
    assert not domain.contains(_rows(2106)) and domain.contains(_rows(2107)) and domain.contains(_rows(32768))
    schemas, errors = ContractRegistry.default().read_schemas(attn_proj_prefill.__name__)
    assert schemas and not errors
    assert min(w.axes["n_rows"] for _, s in schemas for w in s.workloads) == 2107
