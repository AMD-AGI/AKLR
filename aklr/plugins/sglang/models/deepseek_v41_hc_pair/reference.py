# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["QUANTS", "HcPairReference"]

# what follows the boundary: its coefficients alone, or the norm of its collapse that hosts them, with none, the
# fp8-grid bf16 values or the MXFP8 codes and scales of the norm besides
QUANTS = ("none", "fp8_grid", "mxfp8")


def _streams(residual, x=None, pending_post=None, pending_comb=None):
    """The residual copies after the pending post, as float32 and, where there is a post, as the bf16 residual_out:
    each multiply and add float32 in the stated order (separate torch ops round each)."""
    copies = residual.float()
    if x is None:
        return copies, {}
    xf = x.float()
    rows = []
    for k in range(copies.shape[1]):
        v = xf * pending_post[:, k : k + 1].float()
        for j in range(copies.shape[1]):
            v = v + copies[:, j] * pending_comb[:, j, k : k + 1].float()
        rows.append(v.to(torch.bfloat16))
    residual_out = torch.stack(rows, 1)
    return residual_out.float(), {"residual_out": residual_out}


def _collapse(copies, pre_prev):
    """sum_k pre_prev[k] * copy_k, float32 in copy order, rounded to bf16."""
    y = torch.zeros_like(copies[:, 0])
    for k in range(copies.shape[1]):
        y = y + pre_prev[:, k : k + 1].float() * copies[:, k]
    return y.to(torch.bfloat16)


def _coefficients(copies, hc_fn, hc_scale, hc_base, rms_eps, hc_eps, sinkhorn_iters):
    """The mixing coefficients of every copy's columns, float64 throughout, rounded once to float32."""
    hc = copies.shape[1]
    flat = copies.double().flatten(1)  # copy k's column j at k * hidden + j, as hc_fn's columns
    mix = flat @ hc_fn.double().T
    r = torch.rsqrt(flat.square().sum(-1) / flat.shape[1] + rms_eps)[:, None]
    scale, base = hc_scale.double(), hc_base.double()
    pre = torch.sigmoid(mix[:, :hc] * r * scale[0] + base[:hc]) + hc_eps
    post = 2 * torch.sigmoid(mix[:, hc : 2 * hc] * r * scale[1] + base[hc : 2 * hc])
    comb = (mix[:, 2 * hc :] * r * scale[2] + base[2 * hc :]).unflatten(-1, (hc, hc))
    comb = torch.softmax(comb, -1) + hc_eps
    comb = comb / (comb.sum(-2, keepdim=True) + hc_eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(-2, keepdim=True) + hc_eps)
    return {"pre": pre.float(), "post": post.float(), "comb": comb.float()}


def _mxfp8(y):
    """Each 32 consecutive columns of float32 ``y`` over the smallest power of two >= their amax / 448 (the scale
    multiply rounds to float32, amax floored at 1e-10, the exponent clamped to [1, 254]), clamped to +-448 and
    rounded to fp8 e4m3; returns (codes, ue8m0 exponents as int32, scales as float32)."""
    rows = y.shape[0]
    grouped = y.reshape(rows, -1, 32)
    maximum = grouped.abs().amax(-1).clamp_min(1e-10)
    raw = (maximum * (1.0 / 448.0)).contiguous().view(torch.int32)
    exponent = ((raw >> 23) & 0xFF) + ((raw & 0x7FFFFF) != 0).to(torch.int32)
    exponent = exponent.clamp(1, 254)
    scale = (exponent << 23).contiguous().view(torch.float32)
    values = (grouped / scale.unsqueeze(-1)).clamp(-448.0, 448.0)
    return values.to(torch.float8_e4m3fn).reshape(rows, -1), exponent, scale


def _norm(y, weight, eps, quant):
    """The norm of the collapse in float32, rounded to bf16; its quantization from those bf16 values (the fp8-grid
    values rounded to bf16, exact)."""
    yf = y.float()
    rstd = torch.rsqrt(yf.square().mean(-1, keepdim=True) + eps)
    normed = (yf * rstd * weight.float()).to(torch.bfloat16)
    out = {"normed": normed}
    if quant != "none":
        codes, exponent, scale = _mxfp8(normed.float())
        if quant == "mxfp8":
            out["quantized"], out["scales"] = codes, exponent.to(torch.uint8)
        else:
            values = codes.float().unflatten(-1, (-1, 32)) * scale.unsqueeze(-1)
            out["fake_quantized"] = values.flatten(-2).to(torch.bfloat16)
    return out


class HcPairReference(OpReference):
    def __init__(self, norm: str | None) -> None:
        """``norm``: None for the coefficients alone, else the norm's quantization (one of ``QUANTS``)."""
        assert norm is None or norm in QUANTS, norm
        self.norm = norm

    def reference(
        self, *, residual, pre_prev, hc_fn, hc_scale, hc_base, rms_eps=1e-6, hc_eps=1e-6, sinkhorn_iters=20,
        x=None, pending_post=None, pending_comb=None, weight=None, eps=1e-6, **_,
    ):  # fmt: skip
        """The boundary's bf16 streams as the contract states them; the coefficients from the exact sums over all
        of every copy's columns; the norm from the bf16 collapse."""
        copies, out = _streams(residual, x, pending_post, pending_comb)
        y = _collapse(copies, pre_prev)
        if self.norm is None:
            out["y"] = y
        else:
            out |= _norm(y, weight, eps, self.norm)
        return out | _coefficients(copies, hc_fn, hc_scale, hc_base, rms_eps, hc_eps, sinkhorn_iters)
