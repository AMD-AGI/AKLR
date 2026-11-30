# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1's MoE sort + stage-1 mxfp8 quant in one launch (gfx950) against what it replaces:
sglang's small sort, or aiter's own sort where sglang leaves the call to it, and then aiter's
fused_dynamic_mxfp8_quant_moe_sort. Bitwise on everything the stage-1 GEMM reads: the sorted metadata up to
num_valid_ids, the fp8 rows, the scale bytes of the rows that hold a pair; and moe_buf is zeroed.

The route's hand-over inside aiter's fused_moe is checked on a stand-in of fused_moe's first two steps."""

import pytest
import torch

EXPERTS, TOPK, HIDDEN, BLOCK = 385, 7, 5120, 32
GROUPS = HIDDEN // 32


def _routing(m: int, crowded: bool, seed: int, masked: int = 0):
    """DeepSeek-V4.1's pairs: six routed experts of 384 and the shared one, fused in as expert 384. The last
    ``masked`` rows carry no weight, as the rows sglang masks out do."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    pool = 24 if crowded else EXPERTS - 1
    routed = torch.stack([torch.randperm(pool, device="cuda", generator=gen)[: TOPK - 1] for _ in range(m)])
    ids = torch.cat([routed, torch.full((m, 1), EXPERTS - 1, device="cuda")], 1).to(torch.int32).contiguous()
    weights = torch.rand(m, TOPK, device="cuda", generator=gen).contiguous()
    if masked:
        weights[m - masked :] = 0
    x = (torch.randn(m, HIDDEN, device="cuda", generator=gen) * 3).to(torch.bfloat16)
    return ids, weights, x


def _buffers(m: int):
    """Sort outputs sized as aiter sizes them, filled with what no sort writes."""
    padded = m * TOPK + EXPERTS * BLOCK - TOPK
    return (
        torch.full((padded,), -7, dtype=torch.int32, device="cuda"),
        torch.full((padded,), -7.0, device="cuda"),
        torch.full(((padded + BLOCK - 1) // BLOCK,), -7, dtype=torch.int32, device="cuda"),
        torch.empty(2, dtype=torch.int32, device="cuda"),
        torch.full((m, HIDDEN), 1.0, dtype=torch.bfloat16, device="cuda"),
    )


def _stock(ids, weights, x):
    import aiter.fused_moe as fm
    from aiter.ops.quant import fused_dynamic_mxfp8_quant_moe_sort
    from sglang.kernels.ops.moe import moe_sorting_small as small

    m = ids.shape[0]
    sorted_ids, sorted_weights, sorted_experts, num_valid, moe_buf = _buffers(m)
    if small._small_sort_supported(ids, BLOCK, None, None, EXPERTS, emit_mx=False):
        small._run_small_sort(
            ids, weights, sorted_ids, sorted_weights, sorted_experts, num_valid, moe_buf, BLOCK, None, EXPERTS
        )
    else:
        sorted_ids, sorted_weights, sorted_experts, num_valid, moe_buf = fm._moe_sorting_impl(
            ids, weights, EXPERTS, HIDDEN, torch.bfloat16, BLOCK, None, None, 0, True
        )
    q, scale = fused_dynamic_mxfp8_quant_moe_sort(
        x,
        sorted_ids=sorted_ids,
        num_valid_ids=num_valid,
        token_num=m,
        topk=TOPK,
        block_size=BLOCK,
        sorted_weights=sorted_weights,
        num_experts_upper_bound=EXPERTS,
    )
    return sorted_ids, sorted_weights, sorted_experts, num_valid, moe_buf, q, scale


def _scale_bytes(scale, rows):
    """The scale bytes of sorted ``rows``, every group, read at aiter's swizzled addresses."""
    rows = rows.long()[:, None]
    y = torch.arange(GROUPS, device=scale.device)[None, :]
    address = (rows // 32) * (GROUPS * 32) + (rows % 16) * 4 + (rows % 32) // 16
    address = address + (y // 8) * 256 + (y % 4) * 64 + ((y % 8) // 4) * 2
    return scale.view(torch.uint8).flatten()[address]


def _assert_same(ours, stock, m: int) -> None:
    sorted_ids, sorted_weights, sorted_experts, num_valid, moe_buf, q, scale = ours
    s_ids, s_weights, s_experts, s_valid, _, s_q, s_scale = stock
    assert num_valid.tolist() == s_valid.tolist()
    n = int(s_valid[0])
    assert torch.equal(sorted_ids[:n], s_ids[:n])
    assert torch.equal(sorted_weights[:n], s_weights[:n])
    assert torch.equal(sorted_experts[: n // BLOCK], s_experts[: n // BLOCK])
    assert not moe_buf.any()
    assert torch.equal(q.view(torch.uint8), s_q.view(torch.uint8))
    held = torch.nonzero((s_ids[:n] & 0xFFFFFF) < m).flatten()
    assert torch.equal(_scale_bytes(scale, held), _scale_bytes(s_scale, held))


@pytest.mark.gfx950
@pytest.mark.parametrize("crowded", [False, True], ids=["spread", "crowded"])
@pytest.mark.parametrize("m", [1, 6, 7, 36, 96, 192, 288])
def test_sort_quant_is_the_stock_sort_and_quant(m, crowded):
    pytest.importorskip("aiter")
    pytest.importorskip("sglang")
    from aklr.plugins.sglang.layers.moe_topk.dsv4_sort_quant import sort_quant

    ids, weights, x = _routing(m, crowded, seed=m)
    stock = _stock(ids, weights, x)
    sorted_ids, sorted_weights, sorted_experts, num_valid, moe_buf = _buffers(m)
    q = torch.empty(m, HIDDEN, dtype=torch.float8_e4m3fn, device="cuda")
    scale = torch.zeros((sorted_ids.numel() + 31) // 32 * 32, GROUPS, dtype=torch.uint8, device="cuda")
    sort_quant(
        ids,
        weights,
        x,
        sorted_ids,
        sorted_weights,
        sorted_experts,
        num_valid,
        moe_buf,
        BLOCK,
        EXPERTS,
        q,
        scale,
    )
    torch.cuda.synchronize()
    _assert_same((sorted_ids, sorted_weights, sorted_experts, num_valid, moe_buf, q, scale), stock, m)


@pytest.mark.gfx950
@pytest.mark.parametrize("m, masked", [(6, 1), (8, 8), (48, 13), (192, 64)])
def test_rows_without_weight_are_zeroed_as_aiters_quant_zeroes_them(m, masked):
    pytest.importorskip("aiter")
    pytest.importorskip("sglang")
    from aklr.plugins.sglang.layers.moe_topk.dsv4_sort_quant import sort_quant

    ids, weights, x = _routing(m, False, seed=m, masked=masked)
    stock = _stock(ids, weights, x)
    assert not stock[5].view(torch.uint8)[m - masked :].any()
    sorted_ids, sorted_weights, sorted_experts, num_valid, moe_buf = _buffers(m)
    q = torch.empty(m, HIDDEN, dtype=torch.float8_e4m3fn, device="cuda")
    scale = torch.full(((sorted_ids.numel() + 31) // 32 * 32, GROUPS), 77, dtype=torch.uint8, device="cuda")
    sort_quant(
        ids,
        weights,
        x,
        sorted_ids,
        sorted_weights,
        sorted_experts,
        num_valid,
        moe_buf,
        BLOCK,
        EXPERTS,
        q,
        scale,
    )
    torch.cuda.synchronize()
    _assert_same((sorted_ids, sorted_weights, sorted_experts, num_valid, moe_buf, q, scale), stock, m)


@pytest.fixture
def fused_moe_stand_in():
    """aiter.fused_moe with fused_moe replaced by its first two steps, the sort and the stage-1 quant, and the
    route's three functions installed around them; aiter's own functions are put back afterwards."""
    pytest.importorskip("sglang")
    fm = pytest.importorskip("aiter.fused_moe")
    from aklr.plugins.sglang.layers.moe_topk import dsv4_sort_quant_route as route

    names = ("fused_moe", "_moe_sorting_impl", "fused_dynamic_mxfp8_quant_moe_sort")
    saved = {name: getattr(fm, name) for name in names}
    calls = []

    def sort(*args, **kwargs):
        calls.append("sort")
        return saved["_moe_sorting_impl"](*args, **kwargs)

    def quant(*args, **kwargs):
        calls.append("quant")
        return saved["fused_dynamic_mxfp8_quant_moe_sort"](*args, **kwargs)

    def fused_moe(hidden_states, w1, w2, topk_weight, topk_ids, **kwargs):
        m, topk = topk_ids.shape
        sorted_ids, sorted_weights, sorted_experts, num_valid, moe_buf = fm._moe_sorting_impl(
            topk_ids, topk_weight, EXPERTS, hidden_states.shape[1], torch.bfloat16, BLOCK, None, None, 0, True
        )
        q, scale = fm.fused_dynamic_mxfp8_quant_moe_sort(
            hidden_states,
            sorted_ids=sorted_ids,
            num_valid_ids=num_valid,
            token_num=m,
            topk=topk,
            block_size=BLOCK,
            sorted_weights=sorted_weights,
            num_experts_upper_bound=EXPERTS,
        )
        return sorted_ids, sorted_weights, sorted_experts, num_valid, moe_buf, q, scale

    fm.fused_moe, fm._moe_sorting_impl, fm.fused_dynamic_mxfp8_quant_moe_sort = fused_moe, sort, quant
    try:
        route._install()
        yield fm, calls
    finally:
        for name, fn in saved.items():
            setattr(fm, name, fn)


def _call(fm, ids, weights, x):
    from aiter import QuantType

    w1 = torch.empty(0, dtype=torch.uint8, device="cuda").view(torch.float4_e2m1fn_x2)
    out = fm.fused_moe(
        x, w1, None, weights, ids, quant_type=QuantType.per_1x32, quant_dtype_a=torch.float8_e4m3fn
    )
    torch.cuda.synchronize()
    return out


@pytest.mark.gfx950
def test_route_hands_aiter_its_sort_and_quant_at_deepseek_v41s_shape(fused_moe_stand_in):
    fm, calls = fused_moe_stand_in
    ids, weights, x = _routing(36, False, seed=0)
    ours = _call(fm, ids, weights, x)
    assert calls == []
    _assert_same(ours, _stock(ids, weights, x), 36)


@pytest.mark.gfx950
def test_route_leaves_other_calls_to_aiter(fused_moe_stand_in):
    fm, calls = fused_moe_stand_in
    ids, weights, x = _routing(6, False, seed=0)
    # past the pairs the kernel was measured ahead at
    many = _routing(320, False, seed=1)
    _call(fm, *many)
    assert calls == ["sort", "quant"]
    # a strided view of the hidden states
    del calls[:]
    wide = torch.cat([x, x], 1)[:, ::2]
    _call(fm, ids, weights, wide)
    assert calls == ["sort", "quant"]
    # a sort outside fused_moe, and a quant of other hidden states than the sort's
    del calls[:]
    fm._moe_sorting_impl(ids, weights, EXPERTS, HIDDEN, torch.bfloat16, BLOCK, None, None, 0, True)
    assert calls == ["sort"]
