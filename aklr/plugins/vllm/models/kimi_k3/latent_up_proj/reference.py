# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The latent RMSNorm and the up-projection into this rank's columns, in float32: the norm rounded to bf16 once
(latent * rstd * weight, as aiter's norm kernel rounds), the shared columns rounded to bf16 after the addmm (its
epilogue adds the shared partial in float32)."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["KimiK3LatentUpProjReference"]


def _bf16(x):
    """``x`` rounded to bf16 (to nearest even), in its own dtype."""
    return x.to(torch.bfloat16).to(x.dtype)


class KimiK3LatentUpProjReference(OpReference):
    def reference(self, *, latent, norm_weight, up_weight, shared, eps=1e-5, **_):
        """normed, and shared as the call leaves it; the call's tensors are not written."""
        x = latent.float()
        rstd = (x.square().mean(-1, keepdim=True) + eps).rsqrt()
        normed = _bf16(x * rstd * norm_weight.float())
        new_shared = _bf16(shared.float() + normed @ up_weight.float().T)
        return {"normed": normed.to(latent.dtype), "shared": new_shared.to(shared.dtype)}
