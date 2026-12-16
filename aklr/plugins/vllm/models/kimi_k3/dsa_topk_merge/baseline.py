# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs: its ROCm merge (``pack_dcp_candidates``, the group's ``all_gather`` along dim 1,
``select_dcp_candidates`` into the ids) over vLLM's TP group, which has the DCP group's ranks in the deployment
(TP8 with DCP8), set up over the caller's process group on the first call."""

import torch

from aklr.core.contract.baseline import DistOpBaseline
from aklr.plugins.vllm.models.kimi_k3.latent_moe.baseline import _captures_in_vllm_graph_capture, _vllm_tp

__all__ = ["KimiK3VllmDsaTopkMergeBaseline"]


class KimiK3VllmDsaTopkMergeBaseline(DistOpBaseline):
    """vLLM's merge needs no setup of its own: vLLM's TP group is set up at the first call."""

    def profile(self, fn):
        """DistOpBaseline's, its graphs captured as vLLM captures them (``_captures_in_vllm_graph_capture``)."""
        with _captures_in_vllm_graph_capture():
            return super().profile(fn)

    def baseline(
        self,
        *,
        logits,
        topk_indices,
        row_starts,
        dcp_size=8,
        cp_interleave=1,
        ids=None,
        counts=None,
        storage="row_major",
    ):
        """vLLM's ids, written into ids (vLLM writes them over topk_indices: the bench's ids are their own, so every
        call merges the same candidates), and each row's count of them (vLLM's merge has none to give: counted from
        the ids). One rank has no group to gather over: its keys are the row's."""
        from vllm.model_executor.kernels.attention.dsa.dcp_indexer_rocm import (
            pack_dcp_candidates,
            select_dcp_candidates,
        )

        ids = torch.empty_like(topk_indices) if ids is None else ids
        _, rank = _vllm_tp(dcp_size, topk_indices.device)
        packed = pack_dcp_candidates(logits, topk_indices, rank, dcp_size, cp_interleave, row_starts)
        if dcp_size > 1:
            from vllm.distributed.parallel_state import get_tp_group

            packed = get_tp_group().all_gather(packed, dim=1)
        select_dcp_candidates(packed, ids)
        counted = (ids >= 0).sum(dim=-1, dtype=ids.dtype)
        return {"ids": ids, "counts": counted if counts is None else counts.copy_(counted)}
