# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs for the call without replicas: every rank amd_kernels' ``relu2_norm_experts`` on its own experts
(``ergo_routed_experts``' baseline), each route on its expert's owner. Its out is another split of the same routes
over the group (the owners'), whose sum over the ranks is the op's: the all-reduce after it reads the sum alone. The
group's time is its slowest rank's, the owner of the most activated experts."""

import torch.distributed as dist

from aklr.core.contract.baseline import DistOpBaseline
from aklr.plugins.vllm.models.ergo.routed_experts import balance
from aklr.plugins.vllm.models.ergo.routed_experts.baseline import ErgoRoutedExpertsBaseline

__all__ = ["ErgoRoutedExpertsBalancedBaseline"]


class ErgoRoutedExpertsBalancedBaseline(DistOpBaseline):
    def baseline(self, *, w1, w1_scale, w2, w2_scale, norm_scale, ep_size=8, **call):
        if ep_size != balance.RANKS or dist.get_world_size() != ep_size:
            raise NotImplementedError(f"the stock split needs a group of {balance.RANKS} ranks")
        own = {k: call[k] for k in ("x_codes", "x_scales", "topk_weights", "topk_ids", "eps")}
        return ErgoRoutedExpertsBaseline().baseline(
            **own,
            w1=w1,
            w1_scale=w1_scale,
            w2=w2,
            w2_scale=w2_scale,
            norm_scale=norm_scale[: balance.LOCAL],
            expert_offset=balance.LOCAL * dist.get_rank(),
        )
