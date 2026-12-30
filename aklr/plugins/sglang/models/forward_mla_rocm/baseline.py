# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 0.5.24.dev809 runs on gfx950 for rocm_absorb_v_bmm on bf16 weights at unit scale, w_vc
not contiguous (Kimi-K3.1-Pro's): torch.bmm into the (heads, tokens, v) view of a (tokens, heads, v)
buffer."""

import torch
from torch.utils.weak import WeakTensorKeyDictionary

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MlaVAbsorbBaseline", "MlaVProjectBaseline", "MlaVProjectLseBaseline"]


class MlaVAbsorbBaseline(OpBaseline):
    def baseline(self, *, attn_output, w_vc, output=None):
        """torch.bmm as rocm_absorb_v_bmm calls it: attn_output's (heads, tokens, 512) view times the
        (heads, 512, v) view of w_vc sglang holds, into the transposed view of its _bmm_buf."""
        if output is None:
            output = attn_output.new_empty((attn_output.shape[0], w_vc.shape[0], w_vc.shape[1]))
        torch.bmm(
            attn_output.to(torch.bfloat16).transpose(0, 1), w_vc.transpose(1, 2), out=output.transpose(0, 1)
        )
        return {"output": output}


# w_vc's rows as sglang holds a DCP replica of them: (heads, 512, v) contiguous, made once per weight
_REPLICAS = WeakTensorKeyDictionary()


class MlaVProjectBaseline(OpBaseline):
    def baseline(self, *, attn_output, w_vc, output=None):
        """torch.bmm as _dcp_project_partials calls it: attn_output's (heads, tokens, 512) view times the replica
        w_vc_qrep, a contiguous (heads, 512, v) tensor (dcp_group.all_gather's), into the transposed view of a
        (tokens, heads, v) buffer. The contract's w_vc is that replica's rows, v first: the replica is made from
        them once per weight, outside the timed calls after the first."""
        replica = _REPLICAS.get(w_vc)
        if replica is None:
            replica = _REPLICAS[w_vc] = w_vc.transpose(1, 2).contiguous()
        if output is None:
            output = attn_output.new_empty((attn_output.shape[0], w_vc.shape[0], w_vc.shape[1]))
        torch.bmm(attn_output.transpose(0, 1), replica, out=output.transpose(0, 1))
        return {"output": output}


class MlaVProjectLseBaseline(MlaVProjectBaseline):
    def baseline(self, *, attn_output, w_vc, lse, storage="row_major", output=None, lse_out=None):
        """What Kimi-K3's verify route runs for the two: MlaVProjectBaseline's torch.bmm, then the copy of the
        LSEs into the exchange's buffer."""
        output = super().baseline(attn_output=attn_output, w_vc=w_vc, output=output)["output"]
        if lse_out is None:
            lse_out = lse.new_empty(lse.shape)
        lse_out.copy_(lse)
        return {"output": output, "lse_out": lse_out}
