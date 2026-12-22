# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch."""

import torch.nn.functional as F

from aklr.core.contract.reference import OpReference

__all__ = ["FusedMoeBf16Reference"]


class FusedMoeBf16Reference(OpReference):
    def reference(self, *, hidden_states, w1, w2, topk_weights, topk_ids, **_):
        """Each token through its top-k experts, weighted by its routing weights, summed. The gated product
        is rounded to hidden_states' dtype, as aiter's two stages hand it over."""
        ids = topk_ids.long()
        x = hidden_states.float()
        out = x.new_zeros((*ids.shape, w2.shape[1]))
        for expert in ids.unique().tolist():
            routed = ids == expert
            tokens = routed.nonzero(as_tuple=True)[0]  # topk_ids rows are distinct
            gate, up = (x[tokens] @ w1[expert].float().mT).chunk(
                2, dim=-1
            )  # w1 stores [gate | up] along its rows
            gated = (F.silu(gate) * up).to(hidden_states.dtype).float()
            out[routed] = gated @ w2[expert].float().mT
        out = out * topk_weights.float().unsqueeze(-1)
        return {"out": out.sum(dim=1).to(hidden_states.dtype)}
