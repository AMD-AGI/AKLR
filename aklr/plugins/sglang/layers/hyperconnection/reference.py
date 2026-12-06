# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The gated residual from its math, in float32; the roundings are the outputs' and residual_out's,
which the norm reads as the residual stream holds it."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = [
    "HcCombineNormDownReference",
    "HcCombineNormReference",
    "HcMixReference",
    "HcMixUpReference",
]

_CHUNK_TOKENS = 4096  # float32 [4096, 4 * 8192] is 0.5 GB


class HcMixReference(OpReference):
    def reference(self, *, x, w_down, w_up, hc_count, **_):
        """The gated mean of the streams, chunked over tokens."""
        n, width = x.shape
        hs = width // hc_count
        down, up = w_down.float(), w_up.float()
        out = torch.empty((n, hs), dtype=torch.float32, device=x.device)
        for start in range(0, n, _CHUNK_TOKENS):
            rows = x[start : start + _CHUNK_TOKENS].float()
            gate = torch.sigmoid(torch.nn.functional.silu((rows @ down.T) / hc_count) @ up.T)
            out[start : start + _CHUNK_TOKENS] = (gate * rows).view(-1, hc_count, hs).mean(dim=1)
        return {"out": out.to(x.dtype)}


class HcCombineNormReference(OpReference):
    def reference(self, *, residual, block_output, x_normed, w_inject, norm_weight, eps, hc_count, **_):
        """residual_out, then normed_out from residual_out rounded to the residual's dtype."""
        n, width = residual.shape
        hs = width // hc_count
        inject, weight = w_inject.float(), 1.0 + norm_weight.float().view(hc_count, hs)
        residual_out = torch.empty_like(residual)
        normed_out = torch.empty_like(residual)
        for start in range(0, n, _CHUNK_TOKENS):
            rows = slice(start, start + _CHUNK_TOKENS)
            gate = 2.0 * torch.sigmoid((x_normed[rows].float() @ inject.T) / hc_count)
            streams = (
                residual[rows].float().view(-1, hc_count, hs)
                + block_output[rows].float()[:, None] * gate[..., None]
            )
            streams = streams.to(residual.dtype).float()
            residual_out[rows] = streams.view(-1, width).to(residual.dtype)
            rms = torch.rsqrt(streams.square().mean(dim=-1, keepdim=True) + eps)
            normed_out[rows] = (streams * rms * weight).view(-1, width).to(residual.dtype)
        return {"residual_out": residual_out, "normed_out": normed_out}


class HcCombineNormDownReference(OpReference):
    def reference(self, *, w_down, hc_count, **kwargs):
        """hc_combine_norm's outputs, then the down projection of normed_out as the next mix reads it."""
        outs = HcCombineNormReference().reference(hc_count=hc_count, **kwargs)
        t = torch.nn.functional.silu((outs["normed_out"].float() @ w_down.float().T) / hc_count)
        return {**outs, "t_out": t.to(outs["normed_out"].dtype)}


class HcMixUpReference(OpReference):
    def reference(self, *, x, t, w_up, hc_count, **_):
        """The gated mean of the streams given the gate's low-rank activation, chunked over tokens."""
        n, width = x.shape
        hs = width // hc_count
        up = w_up.float()
        out = torch.empty((n, hs), dtype=torch.float32, device=x.device)
        for start in range(0, n, _CHUNK_TOKENS):
            rows = slice(start, start + _CHUNK_TOKENS)
            gate = torch.sigmoid(t[rows].float() @ up.T)
            out[rows] = (gate * x[rows].float()).view(-1, hc_count, hs).mean(dim=1)
        return {"out": out.to(x.dtype)}
