# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs: its ``dcp_a2a_lse_reduce`` (the pack with its empty-shard mask, the RCCL all-to-all, the merge)
on vLLM's TP group, which has the DCP group's ranks in the deployment (TP8 with DCP8), set up over the caller's
process group on the first call."""

import torch.distributed as dist

from aklr.core.contract.baseline import DistOpBaseline
from aklr.plugins.vllm.models.kimi_k3.latent_moe.baseline import _captures_in_vllm_graph_capture, _vllm_tp

__all__ = ["KimiK3VllmDcpCombineBaseline"]


class KimiK3VllmDcpCombineBaseline(DistOpBaseline):
    """vLLM's three launches need no setup of their own: vLLM's TP group is set up at the first call."""

    def profile(self, fn):
        """DistOpBaseline's, its graphs captured as vLLM captures them (``_captures_in_vllm_graph_capture``)."""
        with _captures_in_vllm_graph_capture():
            return super().profile(fn)

    def baseline(
        self,
        *,
        partials,
        lse,
        seq_lens,
        query_start_loc,
        tp_size=8,
        base_e=True,
        out=None,
        storage="row_major",
    ):
        """This rank's heads of vLLM's merge, into ``out`` where the caller gives it (vLLM's own allocation
        else)."""
        from vllm.distributed.parallel_state import get_tp_group
        from vllm.v1.attention.ops.dcp import dcp_a2a_lse_reduce

        if tp_size == 1:
            # vLLM runs no merge on one rank (a DCP group of one has no shard to combine)
            raise NotImplementedError("vLLM's DCP merge runs on a group of two ranks or more")
        if not dist.is_initialized() or dist.get_world_size() != tp_size:
            raise NotImplementedError(f"vLLM's DCP merge needs a group of {tp_size} ranks")
        _vllm_tp(tp_size, partials.device)
        merged = dcp_a2a_lse_reduce(
            partials,
            lse,
            get_tp_group(),
            is_lse_base_on_e=base_e,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            out=out,
        )
        return {"out": merged}
