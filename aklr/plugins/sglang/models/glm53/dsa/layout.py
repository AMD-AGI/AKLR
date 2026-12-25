# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""How sglang holds what GLM-5.3's sparse attention computes with on gfx950: FP8 weights and activations, and
the index cache.
"""

import torch

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
BLOCK = 128  # an FP8 weight has a scale a 128 x 128 block, an FP8 activation one for 128 values of a row
TILE = 16  # rows by columns of a tile of a shuffled weight, keys by values of a tile of the index cache
PAGE = 64  # tokens of a page of the KV cache and of the index cache
TOPK = 2048  # KV entries a row attends
ROPE = 64  # rotated values: the last of a query head and of a KV entry, the first of an index query and key
INDEX_DIM = 128  # values of an index query and of an index key
LEAST_INDEX_AMAX = 1e-4  # an index query or key of smaller values is quantized as if this were its largest


def bf16(x: torch.Tensor) -> torch.Tensor:
    """x rounded to bf16, in fp32."""
    return x.to(torch.bfloat16).float()


def quantized(x: torch.Tensor) -> torch.Tensor:
    """x rounded to FP8, each 128 values of the last axis at a scale of their own, in fp32."""
    groups = []
    for group in x.split(BLOCK, dim=-1):
        scale = group.abs().amax(-1, keepdim=True).clamp(min=1e-10) * (1 / FP8_MAX)
        groups.append((group * (1 / scale)).clamp(-FP8_MAX, FP8_MAX).to(FP8).float() * scale)
    return torch.cat(groups, dim=-1)


def fp8_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """x @ weight.T in fp32, of x quantized; the weight [n, k] and its scales as fp8_weight gives them."""
    n, k = weight.shape
    codes = weight.float().reshape(n // TILE, k // TILE, TILE, TILE).transpose(1, 2).reshape(n, k)
    return quantized(x.float()) @ (codes * _by_value(scale, n, k)).T


def fp8_weight(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A linear's weight [n, k] as sglang holds it for aiter: FP8 codes in tiles, as aiter's shuffle_weight
    leaves them and marked so, and the scale of each block, which brings its largest magnitude to 448.
    """
    n, k = values.shape
    blocks = [block.unflatten(1, (-1, BLOCK)).abs().amax((0, 2)) for block in values.split(BLOCK)]
    scale = torch.stack(blocks) / FP8_MAX
    codes = (values / _by_value(scale, n, k)).to(FP8)
    shuffled = codes.view(n // TILE, TILE, k // TILE, TILE).transpose(1, 2).reshape(n, k).contiguous()
    shuffled.is_shuffled = True  # type: ignore[attr-defined]  # sglang's mark, not a field of a tensor
    return shuffled, scale


def _by_value(scale: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """The scale of each value of a weight [n, k]. The last block may have fewer rows."""
    return scale.repeat_interleave(BLOCK, 0)[:n].repeat_interleave(BLOCK, 1)[:, :k]


def index_views(cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The two parts of an index cache [pages, bytes], as views of it: the keys' FP8 values [pages, 4, 8, 16,
    16] and their fp32 scales [pages, 64]. Key k of a page has value v at [k // 16, v // 16, k % 16, v % 16].
    """
    values = cache[:, : PAGE * INDEX_DIM].view(FP8).view(-1, PAGE // TILE, INDEX_DIM // TILE, TILE, TILE)
    return values, cache[:, PAGE * INDEX_DIM :].view(torch.float32)


def index_keys(cache: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """The keys [*slots, 128] an index cache has at slots, in fp32."""
    values, scales = index_views(cache)
    page, key = slots.long() // PAGE, slots.long() % PAGE
    return values[page, key // TILE, :, key % TILE].flatten(-2).float() * scales[page, key, None]


def write_index_keys(
    cache: torch.Tensor, slots: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor
) -> None:
    """Writes keys to slots [n]: their FP8 codes [n, 128] and scales [n]."""
    values, held_scales = index_views(cache)
    page, key = slots.long() // PAGE, slots.long() % PAGE
    values[page, key // TILE, :, key % TILE] = codes.view(-1, INDEX_DIM // TILE, TILE)
    held_scales[page, key] = scales


def fp8_at_power_of_two(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x [..., 128] in FP8 and its scale [...], as sglang quantizes an index query and an index key: the least
    power of two that brings the largest magnitude to 448 or below.
    """
    mantissa, exponent = torch.frexp(x.abs().amax(-1).clamp(min=LEAST_INDEX_AMAX) / FP8_MAX)
    # frexp's mantissa is in [0.5, 1): of a power of two it is 0.5
    scale = torch.ldexp(torch.ones_like(mantissa), exponent - (mantissa == 0.5).int())
    return (x / scale[..., None]).to(FP8), scale
