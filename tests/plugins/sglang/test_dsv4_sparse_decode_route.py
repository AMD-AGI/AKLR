# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1's sparse decode as one launch (gfx950) against sglang's aiter_sparse_decode_fwd, at the
call structures of its layers on synthetic packed caches: which calls the route takes, and that what it
returns is sglang's result to the rounding of the bf16 output."""

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason

PAGES, PAGE, ROW_BYTES, HEAD_DIM, ROPE_DIM = 16, 256, 584, 512, 64
SCALE = 0.04419417382415922


def _cache():
    # bytes in [0x20, 0x3f] are finite as fp8 e4m3, as a ue8m0 scale and as either half of a bf16
    return torch.randint(0x20, 0x40, (PAGES, PAGE, 1, ROW_BYTES), dtype=torch.uint8, device="cuda").view(
        torch.float8_e4m3fn
    )


def _freqs(positions: int = 4096):
    """The model's RoPE table as sglang hands it over: view_as_real(freqs_cis).flatten(-2)."""
    theta = 1.0 / (10000.0 ** (torch.arange(0, ROPE_DIM, 2, device="cuda").float() / ROPE_DIM))
    angles = torch.arange(positions, device="cuda").float()[:, None] * theta[None, :]
    return torch.view_as_real(torch.polar(torch.ones_like(angles), angles)).flatten(-2).contiguous()


def _call(n: int, heads: int, main: int, extra: int, inv: bool, seed: int = 0):
    torch.manual_seed(seed)
    q = (torch.randn(n, 1, heads, HEAD_DIM, device="cuda") * 0.1).to(torch.bfloat16)
    indices = torch.randint(0, PAGES * PAGE, (n, 1, main), dtype=torch.int32, device="cuda")
    kwargs = {}
    if extra:
        kwargs["extra_k_cache"] = _cache()
        kwargs["extra_indices_in_kvcache"] = torch.randint(
            0, PAGES * PAGE, (n, 1, extra), dtype=torch.int32, device="cuda"
        )
        # the tail of a row's extra keys is -1, as the model pads them
        kwargs["extra_indices_in_kvcache"][:, :, extra - extra // 4 :] = -1
    if inv:
        kwargs["inv_rope"] = (_freqs(), torch.randint(0, 4096, (n,), dtype=torch.int64, device="cuda"))
    return (q, _cache(), indices, torch.randn(heads, device="cuda"), SCALE), kwargs


@pytest.fixture
def route(monkeypatch):
    pytest.importorskip("aiter")
    pytest.importorskip("sglang")
    from aklr.plugins.sglang.layers.sparse_mla import dsv4_decode_route

    monkeypatch.setattr(dsv4_decode_route, "_MODE", "1")
    return dsv4_decode_route


def _stock(args, kwargs):
    from sglang.srt.layers.attention.hip_flash_mla import aiter_sparse_decode_fwd

    return aiter_sparse_decode_fwd(*args, **kwargs)[0]


def _distance(ours, stock) -> float:
    return ((ours.float() - stock.float()).abs().max() / stock.float().abs().max()).item()


# (heads on the rank, main keys, extra keys, inverse RoPE): the SWA layers, the SWA + ratio-128 layers at a
# narrow extra list, the SWA + ratio-4 top-k layers, the DSpark draft's layers
_TWO_TILES = [(32, 128, 0, True), (32, 128, 64, True), (16, 128, 0, True)]


@pytest.mark.gfx950
@pytest.mark.parametrize("n", [1, 6, 48, 192])
@pytest.mark.parametrize("heads, main, extra, inv", _TWO_TILES)
def test_calls_of_at_most_two_key_tiles_are_one_launch_with_sglangs_result(route, n, heads, main, extra, inv):
    args, kwargs = _call(n, heads, main, extra, inv)
    out = route._aiter_sparse_decode_fwd(*args, **kwargs)
    assert isinstance(out, tuple) and out[1] is None
    # bitwise at most points; aiter's epilogue rotates before it rounds to bf16, sglang's after
    assert _distance(out[0], _stock(args, kwargs)) < 4e-3


@pytest.mark.gfx950
@pytest.mark.parametrize(
    "n, heads, main, extra, inv",
    [(24, 32, 128, 512, True), (96, 32, 128, 512, True), (192, 32, 128, 512, True), (288, 32, 128, 512, True)]
    + [(96, 16, 128, 512, True), (192, 16, 128, 512, True), (288, 16, 128, 512, True)]
    + [(24, 64, 192, 0, False), (48, 64, 192, 0, False)],
)
def test_the_split_count_measured_fastest_gives_sglangs_result_to_bf16_rounding(
    route, n, heads, main, extra, inv
):
    args, kwargs = _call(n, heads, main, extra, inv)
    out = route._aiter_sparse_decode_fwd(*args, **kwargs)
    assert isinstance(out, tuple)
    assert _distance(out[0], _stock(args, kwargs)) < 2e-2


@pytest.mark.gfx950
@pytest.mark.parametrize(
    "n, heads, main, extra, inv",
    [(6, 32, 128, 512, True), (400, 32, 128, 512, True), (48, 16, 128, 512, True), (400, 16, 128, 512, True)]
    + [(6, 64, 192, 0, False), (96, 64, 192, 0, False)],
)
def test_calls_sglangs_own_path_is_fastest_at_stay_with_it(route, n, heads, main, extra, inv):
    args, kwargs = _call(n, heads, main, extra, inv)
    assert route._aiter_sparse_decode_fwd(*args, **kwargs) is FallbackReason.NO_WORKLOAD


@pytest.mark.gfx950
def test_bitwise_mode_keeps_only_the_two_tile_calls(route, monkeypatch):
    monkeypatch.setattr(route, "_MODE", "bitwise")
    args, kwargs = _call(24, 32, 128, 512, True)
    assert route._aiter_sparse_decode_fwd(*args, **kwargs) is FallbackReason.OUT_OF_CONTRACT
    args, kwargs = _call(6, 32, 128, 0, True)
    assert isinstance(route._aiter_sparse_decode_fwd(*args, **kwargs), tuple)


@pytest.mark.gfx950
def test_what_the_route_does_not_cover_is_out_of_contract(route, monkeypatch):
    from sglang.srt.layers.attention import hip_flash_mla

    args, kwargs = _call(6, 32, 128, 0, True)
    monkeypatch.setattr(route, "_MODE", "0")
    assert route._aiter_sparse_decode_fwd(*args, **kwargs) is FallbackReason.OUT_OF_CONTRACT
    monkeypatch.setattr(route, "_MODE", "1")
    # another KV layout than the 584-byte rows
    q, cache, *rest = args
    assert (
        route._aiter_sparse_decode_fwd(q, cache[..., :580], *rest, **kwargs) is FallbackReason.OUT_OF_CONTRACT
    )
    # the row counts sglang runs as one split itself, and a split count pinned by its environment
    many, many_kwargs = _call(hip_flash_mla._AITER_SPARSE_SINGLE_SPLIT_MIN_TOKENS, 32, 128, 0, True)
    assert route._aiter_sparse_decode_fwd(*many, **many_kwargs) is FallbackReason.OUT_OF_CONTRACT
    monkeypatch.setattr(hip_flash_mla, "hip_attn_kv_splits", lambda: 2)
    assert route._aiter_sparse_decode_fwd(*args, **kwargs) is FallbackReason.OUT_OF_CONTRACT
