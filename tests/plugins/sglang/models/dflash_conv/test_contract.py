# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DFlash2 draft grouped convolution (K3.1 448 groups): references and route fallbacks on CPU."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.contract.registry import ContractRegistry
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.dflash_conv import api as dflash_api
from aklr.plugins.sglang.models.dflash_conv.contract import DFLASH_CONV_PREPARE
from tests.op_case import OpCase

ROUTES = {declared.target: declared.route for declared in hook.routes()}
PREPARE = ROUTES["sglang.srt.models.dflash.DFlashGroupedConv.prepare"]
FINISH = ROUTES["sglang.srt.models.dflash.DFlashGroupedConv.finish_add_norm"]


def _two_taps(coef0, x0, coef1, x1):
    """Tap 1's product rounded to FP32, then tap 0's multiply fused into the add (in float64, then rounded)."""
    return (coef0.double() * x0.double() + (coef1 * x1).double()).float()


def test_prepare_reference_convolves_side0_and_keeps_side1_deltas():
    ref = OpCase.of("dflash_conv_prepare@1.0").contract.reference
    torch.manual_seed(11)
    m, h, groups, group_size = 5, 7168, 448, 16
    x = torch.randn(m, h, dtype=torch.bfloat16)
    coeff = torch.randn(m, 2 * 2 * groups, dtype=torch.bfloat16)
    base0 = torch.randn(2, h, dtype=torch.bfloat16)
    out = ref.reference(coeff=coeff, x=x, base0=base0)
    # side 0 tap 0 at group g; tap 1 at the previous token inside the 5-row block
    blocks = x.unflatten(-1, (groups, group_size)).float()
    c = coeff.view(m, 2, 2, groups)
    coef0 = base0[0].view(groups, group_size).float() + c[:, 0, 0].float().unsqueeze(-1)
    coef1 = base0[1].view(groups, group_size).float() + c[:, 0, 1].float().unsqueeze(-1)
    prev = torch.zeros_like(blocks)
    prev[1:] = blocks[:-1]
    want = _two_taps(coef0, blocks, coef1, prev).flatten(-2).to(torch.bfloat16)
    assert torch.equal(out["out"], want)
    assert torch.equal(out["d1"], c[:, 1])


def test_finish_reference_adds_residual_and_normalizes_fp32_sum():
    ref = OpCase.of("dflash_conv_finish_add_rmsnorm@1.0").contract.reference
    torch.manual_seed(12)
    m, h, groups = 5, 7168, 448
    x = torch.randn(m, h, dtype=torch.bfloat16)
    d1 = torch.randn(m, 2, groups, dtype=torch.bfloat16)
    base1 = torch.randn(2, h, dtype=torch.bfloat16)
    residual = torch.randn(m, h, dtype=torch.bfloat16)
    weight = (0.5 + torch.rand(h, dtype=torch.float32)).to(torch.bfloat16)
    out = ref.reference(x=x, d1=d1, base1=base1, residual=residual, weight=weight, eps=1e-5)
    blocks = x.unflatten(-1, (groups, 16)).float()
    prev = torch.zeros_like(blocks)
    prev[1:] = blocks[:-1]
    coef0 = base1[0].view(groups, 16).float() + d1[:, 0].float().unsqueeze(-1)
    coef1 = base1[1].view(groups, 16).float() + d1[:, 1].float().unsqueeze(-1)
    conv = _two_taps(coef0, blocks, coef1, prev).flatten(-2).to(torch.bfloat16)
    s = conv.float() + residual.float()
    rstd = torch.rsqrt((s * s).mean(dim=1, keepdim=True) + 1e-5)
    want = (s * rstd * weight.float()).to(torch.bfloat16)
    assert torch.equal(out["residual_out"], s.to(torch.bfloat16))
    assert torch.equal(out["out"], want)


def test_routes_fall_back_for_cpu_calls():
    conv = SimpleNamespace(fused=True)
    x = torch.zeros((5, 7168), dtype=torch.bfloat16)
    assert PREPARE(conv, x) is FallbackReason.OUT_OF_CONTRACT
    coeff = torch.zeros((5, 2, 448), dtype=torch.bfloat16)
    norm = SimpleNamespace()
    assert FINISH(conv, x, coeff, torch.zeros_like(x), norm) is FallbackReason.OUT_OF_CONTRACT


def test_prepare_reference_resets_tap1_across_block_boundary():
    ref = OpCase.of("dflash_conv_prepare@1.0").contract.reference
    torch.manual_seed(21)
    m, h, groups, group_size, block_size = 10, 7168, 448, 16, 5
    x = torch.randn(m, h, dtype=torch.bfloat16)
    coeff = torch.randn(m, 2 * 2 * groups, dtype=torch.bfloat16)
    base0 = torch.randn(2, h, dtype=torch.bfloat16)
    out = ref.reference(coeff=coeff, x=x, base0=base0, block_size=block_size)
    blocks = x.unflatten(-1, (groups, group_size)).float()
    c = coeff.view(m, 2, 2, groups)
    coef0 = base0[0].view(groups, group_size).float() + c[:, 0, 0].float().unsqueeze(-1)
    coef1 = base0[1].view(groups, group_size).float() + c[:, 0, 1].float().unsqueeze(-1)
    prev = torch.zeros_like(blocks)
    for row in range(m):
        if row % block_size != 0:
            prev[row] = blocks[row - 1]
    want = _two_taps(coef0, blocks, coef1, prev).flatten(-2).to(torch.bfloat16)
    assert torch.equal(out["out"], want)
    assert torch.equal(out["d1"], c[:, 1])
    # Confirm row 5 does not bleed row 4 across the block boundary.
    leak_prev = torch.zeros_like(blocks)
    leak_prev[1:] = blocks[:-1]
    leak = _two_taps(coef0, blocks, coef1, leak_prev).flatten(-2).to(torch.bfloat16)
    assert not torch.equal(out["out"][5], leak[5])


def test_finish_reference_resets_tap1_across_block_boundary():
    ref = OpCase.of("dflash_conv_finish_add_rmsnorm@1.0").contract.reference
    torch.manual_seed(22)
    m, h, groups, block_size = 10, 7168, 448, 5
    x = torch.randn(m, h, dtype=torch.bfloat16)
    d1 = torch.randn(m, 2, groups, dtype=torch.bfloat16)
    base1 = torch.randn(2, h, dtype=torch.bfloat16)
    residual = torch.randn(m, h, dtype=torch.bfloat16)
    weight = (0.5 + torch.rand(h, dtype=torch.float32)).to(torch.bfloat16)
    out = ref.reference(
        x=x, d1=d1, base1=base1, residual=residual, weight=weight, eps=1e-5, block_size=block_size
    )
    blocks = x.unflatten(-1, (groups, 16)).float()
    prev = torch.zeros_like(blocks)
    for row in range(m):
        if row % block_size != 0:
            prev[row] = blocks[row - 1]
    coef0 = base1[0].view(groups, 16).float() + d1[:, 0].float().unsqueeze(-1)
    coef1 = base1[1].view(groups, 16).float() + d1[:, 1].float().unsqueeze(-1)
    conv = _two_taps(coef0, blocks, coef1, prev).flatten(-2).to(torch.bfloat16)
    s = conv.float() + residual.float()
    rstd = torch.rsqrt((s * s).mean(dim=1, keepdim=True) + 1e-5)
    want = (s * rstd * weight.float()).to(torch.bfloat16)
    assert torch.equal(out["residual_out"], s.to(torch.bfloat16))
    assert torch.equal(out["out"], want)


class _OnCuda(torch.Tensor):
    """A CPU tensor that says it is on the GPU, so the route's checks past that one are reached."""

    @property
    def is_cuda(self):
        return True


def _on_cuda(shape, dtype=torch.bfloat16):
    return torch.zeros(shape, dtype=dtype).as_subclass(_OnCuda)


@pytest.mark.parametrize(
    "conv_changes, weight_shape, hidden",
    [
        ({"fused": False}, (1792, 7168), {}),
        ({"num_groups": 256}, (1792, 7168), {}),
        ({"block_size": 4}, (1792, 7168), {}),
        ({"taps": 3}, (1792, 7168), {}),
        ({"group_size": 8}, (1792, 7168), {}),
        ({"base_kernel": _on_cuda((2, 2, 3584))}, (1792, 7168), {}),
        ({}, (1792, 7168), {"dtype": torch.float32}),
        ({}, (1792, 7168), {"shape": (5, 3584)}),
        ({}, (1792, 7168), {"strided": True}),
    ],
)
def test_routes_reject_one_unsupported_property_without_calling_projection(
    conv_changes, weight_shape, hidden
):
    def proj(_x):
        raise AssertionError("kernel_projection must not be called when out of contract")

    proj.weight = _on_cuda(weight_shape)
    fields = dict(
        fused=True,
        block_size=5,
        taps=2,
        num_groups=448,
        group_size=16,
        base_kernel=_on_cuda((2, 2, 7168)),
        kernel_projection=proj,
    )
    conv = SimpleNamespace(**{**fields, **conv_changes})
    if hidden.get("strided"):
        x = torch.zeros((7168, 5), dtype=torch.bfloat16).t().as_subclass(_OnCuda)
    else:
        x = _on_cuda(hidden.get("shape", (5, 7168)), hidden.get("dtype", torch.bfloat16))
    assert PREPARE(conv, x) is FallbackReason.OUT_OF_CONTRACT
    assert (
        FINISH(conv, x, _on_cuda((5, 2, 448)), _on_cuda((5, 7168)), SimpleNamespace())
        is FallbackReason.OUT_OF_CONTRACT
    )


@pytest.mark.parametrize("weight_shape", [(1792, 3584), (896, 7168)])
def test_prepare_rejects_another_projection_weight_without_calling_it(weight_shape):
    def proj(_x):
        raise AssertionError("kernel_projection must not be called when out of contract")

    proj.weight = _on_cuda(weight_shape)
    conv = SimpleNamespace(
        fused=True,
        block_size=5,
        taps=2,
        num_groups=448,
        group_size=16,
        base_kernel=_on_cuda((2, 2, 7168)),
        kernel_projection=proj,
    )
    assert PREPARE(conv, _on_cuda((5, 7168))) is FallbackReason.OUT_OF_CONTRACT


def test_schemas_require_triton_and_cover_rows_5_and_10():
    reg = ContractRegistry.default()
    root = Path(__file__).resolve().parents[5] / "aklr/plugins/sglang/models/dflash_conv/impls/triton"
    by_contract: dict[str, list] = {}
    for path in sorted(root.rglob("*.json")):
        schema = reg.parse_schema(path.read_bytes(), str(path))
        by_contract.setdefault(schema.contract_id, []).append(schema)
    for cid in ("dflash_conv_prepare@1.0", "dflash_conv_finish_add_rmsnorm@1.0"):
        schemas = by_contract[cid]
        rows = {s.workloads[0].axes["n_tokens"] for s in schemas}
        assert rows == {5, 10}
        assert all(s.kernel.requires == {"triton": ">=3.7"} for s in schemas)


@pytest.mark.parametrize("rows", [5, 15])
def test_prepare_asks_the_dispatcher_before_the_projection(monkeypatch, rows):
    class OnCuda(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    class Unserved:
        def fallback_reason(self, **kwargs):
            return FallbackReason.NO_WORKLOAD

        def __call__(self, **kwargs):
            raise AssertionError("no launch for a row count the op does not serve")

    def proj(_x):
        raise AssertionError(
            "kernel_projection would run twice: sglang's own prepare runs it after a fallback"
        )

    monkeypatch.setattr(dflash_api, "dflash_conv_prepare", Unserved())
    weight = torch.zeros((1792, 7168), dtype=torch.bfloat16).as_subclass(OnCuda)
    proj.weight = weight
    conv = SimpleNamespace(
        fused=True,
        block_size=5,
        taps=2,
        num_groups=448,
        group_size=16,
        base_kernel=torch.zeros((2, 2, 7168), dtype=torch.bfloat16).as_subclass(OnCuda),
        kernel_projection=proj,
    )
    hidden = torch.zeros((rows, 7168), dtype=torch.bfloat16).as_subclass(OnCuda)
    assert PREPARE(conv, hidden) is FallbackReason.NO_WORKLOAD


@pytest.mark.parametrize("rows", [5, 10])
def test_prepare_serves_the_daily_rows(monkeypatch, rows):
    """The route's own arguments, judged by the contract as the dispatcher judges them."""

    class OnCuda(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    key = FastKeyFnGenerator(FastKeyCodec.from_contract(DFLASH_CONV_PREPARE), None).generate()
    launched = []

    class Served:
        def fallback_reason(self, **kwargs):
            return None if key(kwargs) is not None else FallbackReason.OUT_OF_CONTRACT

        def __call__(self, **kwargs):
            assert key(kwargs) is not None
            launched.append(kwargs)

    def proj(x):
        return (torch.zeros((x.shape[0], 1792), dtype=torch.bfloat16),)

    monkeypatch.setattr(dflash_api, "dflash_conv_prepare", Served())
    proj.weight = torch.zeros((1792, 7168), dtype=torch.bfloat16).as_subclass(OnCuda)
    conv = SimpleNamespace(
        fused=True,
        block_size=5,
        taps=2,
        num_groups=448,
        group_size=16,
        base_kernel=torch.zeros((2, 2, 7168), dtype=torch.bfloat16).as_subclass(OnCuda),
        kernel_projection=proj,
    )
    hidden = torch.zeros((rows, 7168), dtype=torch.bfloat16).as_subclass(OnCuda)
    out, d1 = PREPARE(conv, hidden)
    (launch,) = launched
    assert launch["out"] is out and launch["d1"] is d1
    assert out.shape == (rows, 7168) and d1.shape == (rows, 2, 448)


def _cancelling_pair(mirrored=False):
    """Row 1 sums two products that cancel once each is rounded to FP32: x[1] = 2^30, x[0] = (1 + 2^-7) 2^30,
    base = (1 + 2^-7, -1), group 0 delta = ((1 + 2^-7) 2^-20, -2^-20), all exact in bf16. Tap 0's product is exact and
    tap 1's is not; mirrored swaps the two taps' values, so tap 0's is the inexact one."""
    m, h, taps, groups = 5, 7168, 2, 448
    values = [(1 + 2**-7) * 2.0**30, 2.0**30]
    base_values = [1 + 2**-7, -1.0]
    delta_values = [(1 + 2**-7) * 2.0**-20, -(2.0**-20)]
    if mirrored:
        values, base_values, delta_values = values[::-1], base_values[::-1], delta_values[::-1]
    x = torch.zeros((m, h), dtype=torch.bfloat16)
    x[0], x[1] = values[0], values[1]
    base = torch.zeros((taps, h), dtype=torch.bfloat16)
    base[0], base[1] = base_values[0], base_values[1]
    delta = torch.zeros((m, taps, groups), dtype=torch.bfloat16)
    delta[1, 0, 0], delta[1, 1, 0] = delta_values[0], delta_values[1]
    return x, base, delta


@pytest.mark.parametrize(("mirrored", "residue"), [(False, 0.0), (True, -8.0)])
def test_references_round_a_cancelling_pair_as_sglangs_compiled_conv_does(mirrored, residue):
    """SGLang's compiled conv rounds tap 1's product and fuses tap 0's into the add: what is left of a cancelling pair
    is what tap 0's product lost to FP32, if anything (the values the service path gives on MI355X)."""
    x, base, delta = _cancelling_pair(mirrored)
    m, h = x.shape
    coeff = torch.stack((delta, torch.zeros_like(delta)), dim=1).view(m, -1)
    prepare = OpCase.of("dflash_conv_prepare@1.0").contract.reference
    out = prepare.reference(coeff=coeff, x=x, base0=base)["out"]
    assert torch.equal(out[1, :16], torch.full((16,), residue, dtype=torch.bfloat16))
    assert torch.count_nonzero(out[1, 16:]) == 0
    finish = OpCase.of("dflash_conv_finish_add_rmsnorm@1.0").contract.reference
    got = finish.reference(
        x=x, d1=delta, base1=base, residual=torch.zeros_like(x), weight=torch.ones(h, dtype=torch.bfloat16)
    )
    assert torch.equal(got["residual_out"][1], out[1])


def test_dflash_launches_leave_the_two_taps_products_to_the_kernel():
    """Triton contracts multiply-adds by default and picks the product to fuse; the kernels write tap 0's fma
    themselves and turn contraction off."""
    root = Path(__file__).resolve().parents[5] / "aklr/plugins/sglang/models/dflash_conv/impls/triton"
    sources = [source.content for path in root.rglob("*.json") for source in _parsed(path).kernel.sources]
    assert len(sources) == 4
    for source in sources:
        launches = source.count("_kernel[(")
        assert launches >= 1 and source.count("enable_fp_fusion=False") == launches
        assert "acc = tl.math.fma(coef0, x0, coef * x)" in source


def _parsed(path):
    return ContractRegistry.default().parse_schema(path.read_bytes(), str(path))
