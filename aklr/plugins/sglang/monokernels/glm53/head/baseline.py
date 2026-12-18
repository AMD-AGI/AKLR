# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistBaseline


class Glm53HeadBaseline(DistBaseline):
    """sglang's LogitsProcessor._get_logits, as a server of several ranks runs it on GLM-5.3's hidden states
    in a step's CUDA graph, without DP attention, a logit scale or softcapping: torch's bf16 matmul on this
    rank's rows of the LM head (_compute_lm_head), its TP group's all_gather along the vocabulary (what
    _logits_gatherer runs on gfx950, which has no multicast), then cast_to_float32_logits into float32 logits
    (_copy_logits_to_buffer, there into the graph's logits buffer). setup makes the group as a server makes
    its own, with the communicators a server's has.
    """

    group: Any = None

    @classmethod
    def setup(cls) -> None:
        # on use: AKLR also loads without sglang
        from sglang.srt.distributed.parallel_state import init_model_parallel_group

        ranks = list(range(dist.get_world_size()))
        cls.group = init_model_parallel_group([ranks], torch.cuda.current_device(), "nccl", group_name="tp")

    @classmethod
    def teardown(cls) -> None:
        cls.group.destroy()
        cls.group = None

    def run(self, hidden_states: torch.Tensor, lm_head_weight: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.activation.softcap import cast_to_float32_logits

        own = torch.matmul(hidden_states, lm_head_weight.T)
        gathered = self.group.all_gather(own, dim=-1)
        logits = torch.empty(gathered.shape, dtype=torch.float32, device=gathered.device)
        return cast_to_float32_logits(gathered, logits)
