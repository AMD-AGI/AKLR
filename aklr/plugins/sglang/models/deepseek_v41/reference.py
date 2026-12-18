# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["HcBoundaryReference", "HcSinkhornReference", "WoAMxfp8Reference"]


class HcBoundaryReference(OpReference):
    def reference(self, *, residual, pre_prev, hc_fn, part_mix, x=None, post=None, comb=None, **_):
        """The post's multiplies and adds are float32 in the stated order (separate torch ops round each); the
        collapse sums in copy order in float32; the partials are exact per slice, rounded once to float32."""
        out = {}
        copies = residual.float()
        if x is not None:
            xf = x.float()
            rows = []
            for k in range(copies.shape[1]):
                v = xf * post[:, k : k + 1]
                for j in range(copies.shape[1]):
                    v = v + copies[:, j] * comb[:, j, k : k + 1]
                rows.append(v.to(torch.bfloat16))
            out["residual_out"] = torch.stack(rows, 1)
            copies = out["residual_out"].float()
        y = torch.zeros_like(copies[:, 0])
        for k in range(copies.shape[1]):
            y = y + pre_prev[:, k : k + 1].float() * copies[:, k]
        out["y"] = y.to(torch.bfloat16)
        n_tokens, hc, hidden = copies.shape
        slices = part_mix.shape[0]
        width = hidden // slices
        c = copies.double().reshape(n_tokens, hc, slices, width)
        w = hc_fn.double().reshape(hc_fn.shape[0], hc, slices, width)
        out["part_mix"] = torch.einsum("mksw,nksw->smn", c, w).float()
        out["part_sq"] = c.square().sum((1, 3)).T.contiguous().float()
        return out


class HcSinkhornReference(OpReference):
    def reference(
        self, *, part_mix, part_sq, hc_scale, hc_base, rms_eps=1e-6, hc_eps=1e-6, k, sinkhorn_iters=20, **_
    ):
        """float64 throughout, rounded once to float32."""
        hc = 4
        mix = part_mix.double().sum(0)
        r = torch.rsqrt(part_sq.double().sum(0) / k + rms_eps)[:, None]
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


class WoAMxfp8Reference(OpReference):
    def reference(self, *, o, wo_a, **_):
        """The grouped product in float32, rounded to bf16 as wo_a's output is; then the per-32 fp8
        e4m3 quantization wo_b's operand takes: the scale multiply rounds to float32, its exponent
        rounds upward and is clamped to [1, 254], the codes are the values over that power of two,
        clamped to +-448 and rounded to e4m3."""
        y = torch.einsum("tgd,grd->tgr", o.float(), wo_a.float()).to(torch.bfloat16).float()
        rows = y.shape[0]
        grouped = y.reshape(rows, -1, 32)
        maximum = grouped.abs().amax(-1).clamp_min(1e-10)
        raw = (maximum * (1.0 / 448.0)).contiguous().view(torch.int32)
        exponent = ((raw >> 23) & 0xFF) + ((raw & 0x7FFFFF) != 0).to(torch.int32)
        exponent = exponent.clamp(1, 254)
        scale = (exponent << 23).contiguous().view(torch.float32)
        values = (grouped / scale.unsqueeze(-1)).clamp(-448.0, 448.0)
        quantized = values.to(torch.float8_e4m3fn).reshape(rows, -1)
        return {"quantized": quantized, "scales": exponent.to(torch.uint8)}
