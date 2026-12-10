# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""kimi_k3_fp8_linear from its arithmetic."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = [
    "KimiK3Fp8LinearReference",
    "KimiK3Fp8MoeFrontReference",
    "KimiK3Mxfp8LinearReference",
    "KimiK3Mxfp8MoeFrontReference",
    "dequantize_mxfp8",
    "mxfp8_rows",
    "quantize_mxfp8",
]


class KimiK3Fp8LinearReference(OpReference):
    def reference(self, *, x, weight, weight_scale, out_dtype, **_):
        """The dequantized weight and the products in float32, rounded once to out_dtype."""
        w = weight.float() * weight_scale.float()[:, None]
        return {"out": (x.float() @ w.T).to(out_dtype)}


class KimiK3Fp8MoeFrontReference(OpReference):
    def reference(self, *, x, gate_up_weight, gate_up_scale, router_weight, latent_weight, latent_scale, **_):
        """The front's three blocks in float32: gate_up and latent from their dequantized fp8 rows, the router from
        its bf16 rows."""
        xf = x.float()
        blocks = (
            gate_up_weight.float() * gate_up_scale.float()[:, None],
            router_weight.float(),
            latent_weight.float() * latent_scale.float()[:, None],
        )
        return {"out": torch.cat([xf @ w.T for w in blocks], dim=1)}


# MXFP8 (kimi_k3_mxfp8_linear): a block of 32 values along K, an e8m0 scale and float8_e4m3fn codes; SGLang's ROCm
# rounding (mxfp8_amd_gfx95's fp8_grid_quant), shared with vLLM's W8A8 kernels
_FP8_MAX = 448.0


def quantize_mxfp8(x):
    """The MXFP8 codes [rows, K] (float8_e4m3fn) and e8m0 bytes [rows, K / 32] (uint8) of x [rows, K]: a block's byte
    ((bits(max(amax, 1e-10) * fp32(1 / 448)) + 0x7FFFFF) >> 23) clamped to 1..254, the smallest power of two at least
    amax / 448 in fp32; its codes x / 2^(byte - 127) rounded to nearest even."""
    rows, k = x.shape
    xf = x.float().view(rows, k // 32, 32)
    amax = xf.abs().amax(dim=-1).clamp_min(1e-10)
    bits = (amax * torch.tensor(1.0 / _FP8_MAX, dtype=torch.float32, device=x.device)).view(torch.int32)
    byte = ((bits + 0x7FFFFF) >> 23).clamp(1, 254)
    scale = torch.ldexp(torch.ones_like(amax), (byte - 127).float())
    return (xf / scale[..., None]).to(torch.float8_e4m3fn).view(rows, k), byte.to(torch.uint8)


def dequantize_mxfp8(codes, scales):
    """float32 [rows, K] of MXFP8 codes [rows, K] and e8m0 bytes [rows, K / 32]."""
    rows, k = codes.shape
    scale = torch.ldexp(torch.ones(scales.shape, device=codes.device), scales.view(torch.uint8).float() - 127)
    return (codes.float().view(rows, k // 32, 32) * scale[..., None]).view(rows, k)


def mxfp8_rows(weight, weight_scale):
    """kimi_k3_mxfp8_linear's tiled weight (codes [N / 16][K / 128][64][32] and e8m0 bytes [N / 16][64][K / 128], each
    viewed [N, K] and [N, K / 32]) as row-major codes [N, K] and e8m0 bytes [N, K / 32]: lane 16 g + r of a 16-row
    tile's 128-K chunk holds row r's K 16 g .. + 15 then 64 + 16 g .. + 15, and lane 16 b + r the scale of row r's K
    block b."""
    tiles, chunks = weight.shape[0] // 16, weight.shape[1] // 128
    codes = weight.view(torch.uint8).view(tiles, chunks, 4, 16, 2, 16).permute(0, 3, 1, 4, 2, 5)
    scales = weight_scale.view(torch.uint8).view(tiles, 4, 16, chunks).permute(0, 2, 3, 1)
    rows, k = tiles * 16, chunks * 128
    return codes.reshape(rows, k).view(torch.float8_e4m3fn), scales.reshape(rows, k // 32)


class KimiK3Mxfp8LinearReference(OpReference):
    def reference(self, *, x, weight, weight_scale, out_dtype, **_):
        """x quantized and both operands dequantized, the products in float32, rounded once to out_dtype."""
        xq = dequantize_mxfp8(*quantize_mxfp8(x))
        w = dequantize_mxfp8(*mxfp8_rows(weight, weight_scale))
        return {"out": (xq @ w.T).to(out_dtype)}


class KimiK3Mxfp8MoeFrontReference(OpReference):
    def reference(self, *, x, gate_up_weight, gate_up_scale, router_weight, latent_weight, latent_scale, **_):
        """The front's three blocks in float32: gate_up and latent from x quantized and their dequantized MXFP8 rows,
        the router from x and its bf16 rows."""
        xq = dequantize_mxfp8(*quantize_mxfp8(x))
        blocks = (
            xq @ dequantize_mxfp8(*mxfp8_rows(gate_up_weight, gate_up_scale)).T,
            x.float() @ router_weight.float().T,
            xq @ dequantize_mxfp8(*mxfp8_rows(latent_weight, latent_scale)).T,
        )
        return {"out": torch.cat(blocks, dim=1)}
