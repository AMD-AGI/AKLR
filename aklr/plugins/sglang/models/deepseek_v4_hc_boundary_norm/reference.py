# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["HC_EPS", "HcBoundaryNormReference"]

# DeepSeek-V4's hc_eps (its config's, as sglang's layers pass it)
HC_EPS = 1e-6


class HcBoundaryNormReference(OpReference):
    def reference(
        self,
        *,
        x,
        residual,
        post,
        comb,
        pre_prev,
        hc_fn,
        hc_scale,
        hc_base,
        norm_weight,
        rms_eps,
        norm_eps,
        sinkhorn_iters=20,
        **_,
    ):
        """The post's multiplies and adds float32 in the stated order (separate torch ops round each), rounded to
        bf16; the collapse float32 in copy order, rounded to bf16; the mixing statistics, the coefficients and the
        norm's rstd float64, the coefficients rounded once to float32; the norm rounded to bf16, then the per-32
        fp8 e4m3 quantization of that bf16 norm (scale multiply rounded to float32, exponent rounded upward and
        clamped to [1, 254], codes clamped to +-448)."""
        hc = residual.shape[1]
        copies, xf = residual.float(), x.float()
        rows = []
        for k in range(hc):
            v = xf * post[:, k : k + 1]
            for j in range(hc):
                v = v + copies[:, j] * comb[:, j, k : k + 1]
            rows.append(v.to(torch.bfloat16))
        residual_out = torch.stack(rows, 1)
        copies = residual_out.float()
        y = torch.zeros_like(copies[:, 0])
        for k in range(hc):
            y = y + pre_prev[:, k : k + 1].float() * copies[:, k]
        y = y.to(torch.bfloat16)

        flat = residual_out.double().flatten(1)
        mix = flat @ hc_fn.double().T
        r = torch.rsqrt(flat.square().sum(-1) / flat.shape[1] + rms_eps)[:, None]
        scale, base = hc_scale.double(), hc_base.double()
        pre = torch.sigmoid(mix[:, :hc] * r * scale[0] + base[:hc]) + HC_EPS
        post_out = 2 * torch.sigmoid(mix[:, hc : 2 * hc] * r * scale[1] + base[hc : 2 * hc])
        c = (mix[:, 2 * hc :] * r * scale[2] + base[2 * hc :]).unflatten(-1, (hc, hc))
        c = torch.softmax(c, -1) + HC_EPS
        c = c / (c.sum(-2, keepdim=True) + HC_EPS)
        for _ in range(sinkhorn_iters - 1):
            c = c / (c.sum(-1, keepdim=True) + HC_EPS)
            c = c / (c.sum(-2, keepdim=True) + HC_EPS)

        yd = y.double()
        rstd = torch.rsqrt(yd.square().mean(-1, keepdim=True) + norm_eps)
        norm = (yd * rstd * norm_weight.double()).to(torch.bfloat16)
        grouped = norm.float().reshape(norm.shape[0], -1, 32)
        maximum = grouped.abs().amax(-1).clamp_min(1e-10)
        raw = (maximum * (1.0 / 448.0)).contiguous().view(torch.int32)
        exponent = (((raw >> 23) & 0xFF) + ((raw & 0x7FFFFF) != 0).to(torch.int32)).clamp(1, 254)
        values = (grouped / (exponent << 23).contiguous().view(torch.float32).unsqueeze(-1)).clamp(
            -448.0, 448.0
        )
        return {
            "residual_out": residual_out,
            "y": y,
            "pre_out": pre.float(),
            "post_out": post_out.float(),
            "comb_out": c.float(),
            "x_fp8": values.to(torch.float8_e4m3fn).reshape(norm.shape),
            "x_scale": exponent.to(torch.uint8),
            "norm": norm,
        }
