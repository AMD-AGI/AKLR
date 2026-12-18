# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""ergo_routed_experts_balanced from ergo_routed_experts' reference: a rank's held experts as one block (its own, then
its replicas), each route to an expert balance.assign gives the rank (under the call's replica table) at its slot
there, the others out of range."""

import torch

from aklr.core.contract.reference import DistOpReference
from aklr.plugins.vllm.models.ergo.routed_experts import balance
from aklr.plugins.vllm.models.ergo.routed_experts.reference import ErgoRoutedExpertsReference

__all__ = ["ErgoRoutedExpertsBalancedReference"]


class ErgoRoutedExpertsBalancedReference(DistOpReference):
    def reference(self, calls, rank):
        """out: the routes balance.assign gives ``rank``, on its copies."""
        call = calls[rank]
        held = {n: torch.cat((call[n], call[f"rep_{n}"])) for n in ("w1", "w1_scale", "w2", "w2_scale")}
        ids = call["topk_ids"]
        return ErgoRoutedExpertsReference().reference(
            **{n: call[n] for n in ("x_codes", "x_scales", "topk_weights", "norm_scale", "eps")},
            **held,
            topk_ids=balance.local_slots(ids.cpu(), rank, call["rep_ids"].tolist()).to(ids.device),
            expert_offset=0,
        )
