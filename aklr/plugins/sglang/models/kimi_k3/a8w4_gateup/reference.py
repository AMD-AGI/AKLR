# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The gate-up as its contract states it, in torch: inputs decoded to fp32, each expert's matrix product summed in
fp32, SiTUv2 in fp32, and the output's one rounding to MXFP8."""

import torch

from aklr.core.contract.reference import OpReference
from aklr.plugins.aiter.provider.fused_moe.reference import mxfp4_weight

__all__ = ["KimiK3A8w4GateupReference"]

BLOCK_M, BETA, LINEAR_BETA = 64, 4.0, 25.0


def _mxfp8_rows(h):
    """(codes, scale bytes) of rows ``h`` in MXFP8: each 32 columns on the smallest power of two that is at least
    their largest magnitude (never under 1e-10) over 448."""
    rows, cols = h.shape
    amax = h.view(rows, cols // 32, 32).abs().amax(-1).clamp_min(1e-10) * (1.0 / 448.0)
    mantissa, exponent = torch.frexp(amax)
    code = (exponent - (mantissa == 0.5).to(exponent.dtype) + 127).clamp(1, 254)
    step = torch.ldexp(torch.ones_like(amax), code - 127)
    q = (h.view(rows, cols // 32, 32) / step[..., None]).clamp(-448.0, 448.0)
    return q.reshape(rows, cols).to(torch.float8_e4m3fn), code.to(torch.uint8)


class KimiK3A8w4GateupReference(OpReference):
    def check(self, outputs, expected, schema):
        """The rows in use alone: a kernel need not write the others. The reference leaves their scale codes zero,
        which no row in use has (a code is at least 1)."""
        used = (expected["inter_scale"].view(torch.uint8) != 0).any(-1)

        def rows(tensors):
            return {name: tensors[name].view(torch.uint8)[used].view(tensors[name].dtype) for name in tensors}

        return super().check(rows(outputs), rows(expected), schema)

    def reference(self, *, a, a_scale, w13, w13_scale, sorted_ids, expert_ids, num_valid, **_):
        """inter and inter_scale on the rows in use; rows past num_valid[0], and padding rows (a token not below
        n_tokens), are zero."""
        tokens, rows = a.shape[0], sorted_ids.shape[0]
        inter_dim = w13.shape[1] // 2
        x = a.float() * a_scale.float().repeat_interleave(32, dim=1)
        token = sorted_ids.long() & 0xFFFFFF
        expert = expert_ids.long().repeat_interleave(BLOCK_M)[:rows]
        used = (torch.arange(rows, device=token.device) < int(num_valid[0])) & (token < tokens)
        inter = torch.zeros(rows, inter_dim, dtype=torch.float8_e4m3fn, device=a.device)
        scale = torch.zeros(rows, inter_dim // 32, dtype=torch.uint8, device=a.device)
        for e in expert[used].unique().tolist():
            at = (used & (expert == e)).nonzero().flatten()
            gate, up = (x[token[at]] @ mxfp4_weight(w13[e], w13_scale[e]).T).chunk(2, dim=-1)
            situ = (
                BETA
                * torch.tanh(gate / BETA)
                * torch.sigmoid(gate)
                * (LINEAR_BETA * torch.tanh(up / LINEAR_BETA))
            )
            inter[at], scale[at] = _mxfp8_rows(situ)
        return {"inter": inter, "inter_scale": scale.view(torch.float8_e8m0fnu)}
