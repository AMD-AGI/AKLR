# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["HcSinkhornReference"]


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
