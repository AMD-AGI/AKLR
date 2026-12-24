# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The monokernel's MXFP4 expert params as SGLang keeps them, at either stored intermediate size: aiter's padded 768,
or 640 as is (SGLANG_AITER_K3_OPT=1)."""

import pytest
import torch

from aklr.plugins.sglang.monokernels.qwen38_flash_next import packing

HIDDEN, INTER = 2560, 640


def _shuffle16(rows):
    """aiter's shuffle_weight(w, (16, 16)) of a 1-byte [N, K] (16-row tiles of 32-byte K groups, 16 bytes a lane)."""
    n, kb = rows.shape
    return rows.reshape(n // 16, 16, kb // 32, 2, 16).permute(0, 2, 3, 1, 4).reshape(n, kb)


def _shuffle_scales(scales):
    """aiter's e8m0_shuffle of [rows, groups] (32-row by 8-group blocks), groups already padded to 8."""
    rows, g = scales.shape
    return scales.reshape(rows // 32, 2, 16, g // 8, 2, 4).permute(0, 3, 5, 2, 4, 1).reshape(rows, g)


def _experts(pad, n=2, device="cpu"):
    """n experts in SGLang's layout at stored size ``pad`` and their real rows: (params, [(gate, up, down, gate_s,
    up_s, down_s)] per expert), the padding random, as the kernels never read it."""
    g = torch.Generator().manual_seed(pad)

    def rnd(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, generator=g)

    w13, w13_s, w2, w2_s = (
        rnd(n, 2 * pad, HIDDEN // 2),
        rnd(n, 2 * pad, HIDDEN // 32),
        rnd(n, HIDDEN, pad // 2),
        rnd(n, HIDDEN, 24),
    )
    real = [
        (
            w13[e, :INTER],
            w13[e, pad : pad + INTER],
            w2[e, :, : INTER // 2],
            w13_s[e, :INTER],
            w13_s[e, pad : pad + INTER],
            w2_s[e, :, : INTER // 32],
        )
        for e in range(n)
    ]
    params = {
        "w13": torch.stack([_shuffle16(w) for w in w13]),
        "w13_scale": torch.stack([_shuffle_scales(s) for s in w13_s]),
        "w2": torch.stack([_shuffle16(w) for w in w2]),
        "w2_scale": torch.stack([_shuffle_scales(s) for s in w2_s]),
    }
    return {k: v.to(device) for k, v in params.items()}, real


@pytest.mark.parametrize("pad", [768, 640], ids=["padded", "unpadded"])
def test_an_expert_unshuffles_to_its_real_rows_at_either_size(pad):
    params, real = _experts(pad)
    for e, want in enumerate(real):
        got = packing.unshuffle_moe_expert(params, e)
        assert [tuple(t.shape) for t in got] == [
            (640, 1280),
            (640, 1280),
            (2560, 320),
            (640, 80),
            (640, 80),
            (2560, 20),
        ]
        for a, b in zip(got, want, strict=True):
            assert torch.equal(a, b)


def _meta_params(w13_rows, w2_cols, w13_s_rows=None, w2_s_groups=24):
    def meta(*shape):
        return torch.empty(*shape, dtype=torch.uint8, device="meta")

    return {
        "w13": meta(513, w13_rows, 1280),
        "w2": meta(513, 2560, w2_cols),
        "w13_scale": meta(513, w13_s_rows or w13_rows, 80),
        "w2_scale": meta(513, 2560, w2_s_groups),
    }


@pytest.mark.parametrize("pad", [768, 640], ids=["padded", "unpadded"])
def test_the_params_are_accepted_at_either_size(pad):
    packing.check_moe_params(_meta_params(2 * pad, pad // 2))


@pytest.mark.parametrize(
    "params, match",
    [
        (_meta_params(1024, 256), "not one of"),
        (_meta_params(1536, 320), "w13"),
        (_meta_params(1280, 320, w13_s_rows=1536), "w13_scale"),
        (_meta_params(1280, 320, w2_s_groups=20), "w2_scale"),
    ],
    ids=["intermediate 512", "w13 padded, w2 not", "scales padded, weights not", "w2 scale groups unpadded"],
)
def test_params_of_another_or_a_mixed_size_are_refused(params, match):
    with pytest.raises(AssertionError, match=match):
        packing.check_moe_params(params)
