# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's attention tail as vLLM composes it, in float32: each rank's gated o-norm rounded to bf16 (its Triton
kernel's store), its output projection rounded to bf16 (the GEMM's output), the all-reduce of the ranks' partials
rounded to bf16 once, then the attention boundary unrounded but for its stores (the stream in float32, the pre-FFN
norm's output in bf16)."""

import torch

from aklr.core.contract.reference import DistOpReference

__all__ = ["MuseSparkAttnTailReference"]


def _bf16(x):
    """``x`` rounded to bf16 (to nearest even), in its own dtype."""
    return x.to(torch.bfloat16).to(x.dtype)


class MuseSparkAttnTailReference(DistOpReference):
    def reference(self, calls, rank):
        """ffn_in and new_stream, every rank's, and attn as ``rank``'s call leaves it; the ranks' calls in rank order
        (each on its rank's device, read on ``rank``'s), the sum over ranks in rank order."""
        call = calls[rank]
        device = call["attn"].device

        def read(c, name):
            return c[name].float().to(device)

        projected = mine = None
        for r, c in enumerate(calls):
            attn = read(c, "attn")
            rstd = (attn.square().mean(-1, keepdim=True) + c["o_eps"]).rsqrt()
            gated = _bf16(attn * rstd * read(c, "gate").sigmoid())
            mine = gated if r == rank else mine
            partial = _bf16(gated.flatten(1) @ read(c, "o_weight").T)
            projected = partial if projected is None else projected + partial
        projected = _bf16(projected)
        normed = projected * (projected.square().mean(-1, keepdim=True) + call["post_eps"]).rsqrt()
        new_stream = read(call, "alpha") * read(call, "stream") + read(call, "beta") * normed
        gain = read(call, "norm_weight") + call["gain_center"]
        ffn_in = new_stream * (new_stream.square().mean(-1, keepdim=True) + call["pre_eps"]).rsqrt() * gain
        dtype = call["attn"].dtype
        return {
            "ffn_in": ffn_in.to(dtype),
            "new_stream": new_stream.to(call["stream"].dtype),
            "attn": mine.to(dtype),
        }
