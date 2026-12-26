# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import Baseline
from aklr.plugins.vllm.models.kimi_k3.tp_baseline import KimiK3TpBaseline


class KimiK3DSATopkMergeBaseline(KimiK3TpBaseline):
    """What vLLM's _merge_dcp_topk_global runs: its packing, its all-gather and its selection. The ids go to
    rows of their own, not over the candidates, so that every timed call merges the same ones.
    """

    def run(self, logits: torch.Tensor, topk_indices: torch.Tensor, row_starts: torch.Tensor) -> torch.Tensor:
        # on use: AKLR also loads without vLLM
        from vllm.model_executor.kernels.attention.dsa.dcp_indexer_rocm import (
            pack_dcp_candidates,
            select_dcp_candidates,
        )

        rank, ranks = dist.get_rank(), dist.get_world_size()
        packed = pack_dcp_candidates(logits, topk_indices, rank, ranks, 1, row_starts)
        ids = torch.empty_like(topk_indices)
        select_dcp_candidates(type(self).group.all_gather(packed, dim=1), ids)
        return ids

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """Candidates of every rank chosen from, in billions a second."""
        return {"Gcandidates/s": inputs["topk_indices"].numel() * dist.get_world_size() / ms / 1e6}


class KimiK3DSATopkSelectBaseline(Baseline):
    """vLLM's select_dcp_candidates."""

    def run(self, keys: torch.Tensor, topk: int) -> torch.Tensor:
        # on use: AKLR also loads without vLLM
        from vllm.model_executor.kernels.attention.dsa.dcp_indexer_rocm import select_dcp_candidates

        ids = torch.empty((len(keys), topk), dtype=torch.int32, device=keys.device)
        select_dcp_candidates(keys, ids)
        return ids

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """Candidates chosen from, in billions a second."""
        return {"Gcandidates/s": inputs["keys"].numel() / ms / 1e6}
