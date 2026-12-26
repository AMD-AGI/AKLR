# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import Baseline
from aklr.plugins.vllm.models.kimi_k3.tp_baseline import KimiK3TpBaseline, aiter_on

LATENT = 512  # the e4m3 values of an fp8_ds_mla record


class KimiK3DSASparseMLABaseline(Baseline):
    """What vLLM's ROCMAiterMLASparseImpl.forward_mqa runs in a step with prefills: its Triton kernel for each
    row's KV rows on this rank, -1 for the others, then AITER's sparse MLA, which skips those.
    """

    def run(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        req_id: torch.Tensor,
        block_table: torch.Tensor,
        ranks: int,
        dcp_rank: int,
        interleave: int,
        block_size: int,
        block_stride_rows: int,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with aiter_on():
            return _attend(
                q,
                kv_cache,
                topk_indices,
                req_id,
                block_table,
                ranks,
                dcp_rank,
                interleave,
                block_size,
                block_stride_rows,
                scale,
            )

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of the scores and the sums over the tokens this rank holds, 1 in ranks of a row's."""
        m, heads, width = inputs["q"].shape
        tokens = inputs["topk_indices"].shape[1] / inputs["ranks"]
        return {"TFLOPS": 2 * m * heads * tokens * (width + LATENT) / ms / 1e9}


class KimiK3DSATokenShardBaseline(KimiK3TpBaseline):
    """What vLLM's MLAAttention.forward_impl runs in such a step: the gather of every rank's query heads, the
    attention over this rank's tokens, then dcp_a2a_v_up_proj_lse_reduce.
    """

    def run(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        req_id: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        w_uv: torch.Tensor,
        block_size: int,
        block_stride_rows: int,
        scale: float,
        out: torch.Tensor,
    ) -> None:
        with aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.v1.attention.ops.dcp import dcp_a2a_v_up_proj_lse_reduce

            group = type(self).group
            partials, lse = _attend(
                group.all_gather(q.contiguous(), dim=1),
                kv_cache,
                topk_indices,
                req_id,
                block_table,
                group.world_size,
                group.rank_in_group,
                1,
                block_size,
                block_stride_rows,
                scale,
            )
            requests = torch.arange(len(seq_lens) + 1, dtype=req_id.dtype, device=req_id.device)
            dcp_a2a_v_up_proj_lse_reduce(
                partials,
                lse,
                w_uv,
                out.view(len(out), -1),
                group,
                seq_lens=seq_lens,
                query_start_loc=torch.searchsorted(req_id, requests, out_int32=True),
            )

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of a rank's heads: the scores and the sums over a row's tokens, and the projection."""
        m, heads, width = inputs["q"].shape
        tokens, w_uv = inputs["topk_indices"].shape[1], inputs["w_uv"]
        attention = 2 * m * heads * tokens * (width + LATENT)
        return {"TFLOPS": (attention + 2 * m * w_uv.numel() / dist.get_world_size()) / ms / 1e9}


def _attend(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    req_id: torch.Tensor,
    block_table: torch.Tensor,
    ranks: int,
    dcp_rank: int,
    interleave: int,
    block_size: int,
    block_stride_rows: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    # on use: AKLR also loads without vLLM
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.attention.backends.mla.sparse_utils import triton_filter_and_convert_dcp_index

    m, topk = topk_indices.shape
    indices = triton_filter_and_convert_dcp_index(
        req_id,
        block_table,
        topk_indices,
        ranks,
        dcp_rank,
        interleave,
        BLOCK_SIZE=block_size,
        BLOCK_STRIDE_ROWS=block_stride_rows,
        NUM_TOPK_TOKENS=topk,
        compact_valid_to_front=False,
    )
    out = q.new_empty((m, q.shape[1], LATENT))
    lse = rocm_aiter_ops.triton_sparse_mla_fwd(
        q,
        kv_cache.unsqueeze(1),
        out,
        scale,
        torch.arange(m + 1, dtype=torch.int32, device=q.device) * topk,
        indices.flatten(),
        kv_lora_rank=LATENT,
        qk_rope_head_dim=q.shape[2] - LATENT,
        has_invalid=True,
        return_lse=True,
    )
    return out, lse
