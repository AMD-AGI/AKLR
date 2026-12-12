# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""kimi_k3_fp8_linear from its arithmetic."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["KimiK3Fp8LinearReference", "KimiK3Fp8MoeFrontReference"]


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
