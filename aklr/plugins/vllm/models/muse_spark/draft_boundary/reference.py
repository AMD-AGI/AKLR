# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A boundary of the draft's backbone from its math, in float32, with the two roundings the draft was trained
with: the post-norm's output and the stream are each rounded to the branch's dtype before they are read again."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["MuseSparkDraftBoundaryReference"]


def _rms_norm(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


class MuseSparkDraftBoundaryReference(OpReference):
    def reference(
        self,
        *,
        branch,
        stream,
        alpha,
        beta,
        pre_weight,
        post_eps,
        post_gain,
        pre_eps,
        pre_gain,
        post_weight=None,
        **_,
    ):
        """out and the stream as the call leaves it."""
        dtype = branch.dtype
        x = branch.float()
        if post_weight is not None:
            x = x * (post_weight.float() + post_gain)
        normed = _rms_norm(x, post_eps).to(dtype).float()
        new_stream = alpha.float() * stream.float() + beta.float() * normed
        y = _rms_norm(new_stream.to(dtype).float(), pre_eps) * (pre_weight.float() + pre_gain)
        return {"out": y.to(dtype), "stream": new_stream.to(stream.dtype)}
