# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch: every rank's rows side by side, vLLM's MXFP8 activation quant (its code from the
block's amax, exact here in float64), the dequantized products summed in float64, every rank's columns put in their
places in the five groups, rounded to bf16."""

import torch

from aklr.core.contract.reference import DistOpReference

__all__ = ["EngramKvReference", "mxfp8_quantized"]

BLOCK = 32
FP8_MAX = 448.0
TINY = 2.0**-126


def mxfp8_quantized(x: torch.Tensor) -> torch.Tensor:
    """``x`` [rows, cols] as vLLM's MXFP8 activation quant leaves it, dequantized, float64."""
    blocks = x.float().unflatten(-1, (-1, BLOCK))
    amax = blocks.abs().amax(-1, keepdim=True).clamp_min(TINY).double()
    code = (torch.log2(amax / FP8_MAX).ceil() + 127).clamp(0, 254)
    values = (blocks.double() * torch.exp2(127 - code)).float().to(torch.float8_e4m3fn)
    return (values.double() * torch.exp2(code - 127)).flatten(-2)


def _dequantized(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """An e4m3 weight [rows, cols] times its 32 x 32 block scales, float64."""
    factor = torch.exp2(scale.double() - 127).repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
    return weight.double() * factor


class EngramKvReference(DistOpReference):
    def reference(self, calls, rank):
        """Both layers' whole wkv outputs, the same on every rank."""
        tp = len(calls)
        device = calls[rank]["rows0"].device
        n_tokens, n_cols = calls[rank]["rows0"].shape[0], calls[rank]["wkv0"].shape[0]
        width = n_cols // 5
        kv = []
        for layer in (0, 1):
            x = torch.cat([c[f"rows{layer}"].cpu().flatten(1) for c in calls], dim=1)
            x = mxfp8_quantized(x)
            # [token, rank, group, column of the rank's slice] -> [token, group, rank, column]
            parts = torch.stack(
                [x @ _dequantized(c[f"wkv{layer}"].cpu(), c[f"wkv{layer}_scale"].cpu()).T for c in calls],
                dim=1,
            )
            parts = parts.unflatten(-1, (5, width)).transpose(1, 2)
            kv.append(parts.reshape(n_tokens, 5 * tp * width))
        return {"kv": torch.stack(kv).to(torch.bfloat16).to(device)}
