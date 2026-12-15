# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch.nn.functional as F

from aklr.core.contract.reference import DistOpReference
from aklr.plugins.aiter.provider.fused_moe.reference import expert_routes, fp4_table, mxfp4_weight, mxfp8

__all__ = ["MegaMoeReference"]


class MegaMoeReference(DistOpReference):
    def reference(self, calls, rank):
        """Each token of ``rank`` through its top-k experts of the whole group, weighted, summed.

        Global expert ``e`` is local expert ``e % n_experts`` of rank ``e // n_experts``.
        Rounding points: the input of each linear in MXFP8, the gated activation in the input's
        dtype before it.
        """
        call = calls[rank]
        hidden_states, n_experts = call["hidden_states"], call["w1"].shape[0]
        topk, limit = call["topk_ids"].shape[1], float(call["swiglu_limit"])
        x = mxfp8(hidden_states.float())
        table = fp4_table(x.device)
        out = x.new_zeros((*call["topk_ids"].shape, x.shape[-1]))
        for expert, positions in expert_routes(call["topk_ids"]):
            owner, local = divmod(expert, n_experts)
            owner_call = calls[owner]
            tokens = positions // topk  # topk_ids rows are distinct
            w1 = mxfp4_weight(owner_call["w1"][local], owner_call["w1_scale"][local], table)
            gate, up = (x[tokens] @ w1.mT).chunk(2, dim=-1)  # w1: [gate | up]
            gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
            gated = (F.silu(gate) * up).to(hidden_states.dtype).float()
            w2 = mxfp4_weight(owner_call["w2"][local], owner_call["w2_scale"][local], table)
            out.view(-1, x.shape[-1]).index_copy_(0, positions, mxfp8(gated) @ w2.mT)
        out = (out * call["topk_weights"].float().unsqueeze(-1)).sum(dim=1)
        return {"out": out.to(hidden_states.dtype)}
