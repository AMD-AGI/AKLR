# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs for an index consumer in a verify step with ``--monokernel``: its mono decode runner's K1, the
selection between (``_select``: weights_proj, the indexer's wq_b in MXFP8, ``q_rope_mxfp4_quant``) and the consumer's
gather (``_gather_decode``: the MQA logits of its candidate pool, the top-512, its remap to positions), then K2.

The candidate pool (``build_candidate_gather``) and the rows' key bounds are vLLM's once a step, shared by its four
consumers: built at a call's first sight of its inputs, outside the timed launches. A row seeing every key takes the
candidate layer's top-2048 as vLLM's makes it there: every block, in order."""

import torch

from aklr.plugins.vllm.models.deepseek_v41.index_layer.reference import (
    CANDIDATE_BLOCK,
    CANDIDATES,
    DENSE_KEYS,
    INDEX_DIM,
    INDEX_HEADS,
)
from aklr.plugins.vllm.models.deepseek_v41.mono_layer.baseline import MonoLayerBaseline
from aklr.plugins.vllm.models.deepseek_v41.mono_layer.reference import TOPK

__all__ = ["IndexLayerBaseline"]


class IndexLayerBaseline(MonoLayerBaseline):
    def setup(self):
        super().setup()
        self.pools = {}

    def _pool(self, positions, candidates, index_k, index_block_table):
        """(the rows' key bounds, their block table rows, vLLM's candidate pool, the top-k buffer) of a call's
        inputs."""
        from aiter.ops.triton.attention import pa_mqa_logits_mxfp4 as pa

        key = tuple((t.data_ptr(), t._version) for t in (positions, candidates, index_k, index_block_table))
        if key not in self.pools:
            rows = positions.shape[0]
            ends = (positions + 1).int()
            ids = torch.arange(CANDIDATES, dtype=torch.int32, device=ends.device)
            every = torch.where(ids < (ends[:, None] + CANDIDATE_BLOCK - 1) // CANDIDATE_BLOCK, ids, -1)
            pool = torch.where((ends > DENSE_KEYS)[:, None], candidates, every).contiguous()
            table = index_block_table.expand(rows, -1).contiguous()
            gather = pa.build_candidate_gather(
                pool, ends, table, index_k, INDEX_HEADS, INDEX_DIM, CANDIDATE_BLOCK
            )
            out = torch.empty(rows, TOPK, dtype=torch.int32, device=ends.device)
            self.pools[key] = (ends, table, gather, out)
        return self.pools[key]

    def baseline(
        self,
        *,
        positions,
        cos_sin,
        index_wqb,
        index_wqb_scale,
        index_weights_proj,
        index_k,
        index_block_table,
        candidates,
        rows_per_request=6,
        topk_indices=None,
        **layer,
    ):
        """vLLM's (out, residual_out, post_out, comb_out, pre_out) and top-k (its buffer), the rows' records written
        into swa_cache."""
        from aiter.ops.triton.attention import pa_mqa_logits_mxfp4 as pa
        from vllm.model_executor.kernels.linear.mxfp8.rocm_block32_gemm import rocm_mxfp8_block32_gemm_quant
        from vllm.model_executor.layers.utils import rocm_unquantized_gemm
        from vllm.v1.attention.ops.rocm_paged_mxfp4_indexer import (
            _remap_compact_topk,
            _topk,
            rocm_mxfp4_indexer_q_quant,
        )

        rows = positions.shape[0]
        ends, table, (gather, slot_ends), out = self._pool(positions, candidates, index_k, index_block_table)
        scale = index_wqb_scale.view(torch.float8_e8m0fnu)

        def select(normed, qr):
            weights = rocm_unquantized_gemm(None, normed, index_weights_proj)
            q = rocm_mxfp8_block32_gemm_quant(qr, index_wqb, scale, torch.bfloat16, index_wqb)
            (q4, q_scale), w = rocm_mxfp4_indexer_q_quant(
                positions,
                q.view(rows, INDEX_HEADS, INDEX_DIM),
                cos_sin,
                weights,
                INDEX_DIM**-0.5,
                INDEX_HEADS**-0.5,
            )
            logits = torch.empty(rows, CANDIDATES * CANDIDATE_BLOCK, dtype=torch.float32, device=q.device)
            pa.paged_mxfp4_mqa_logits(
                q4.unsqueeze(1),
                q_scale.view(torch.uint8).view(rows, INDEX_HEADS, -1).unsqueeze(1),
                index_k,
                w,
                ends,
                table,
                logits.shape[1],
                out_logits=logits,
                clean_logits=False,
                row_ends=slot_ends,
                use_gather=True,
                candidates=gather,
            )
            _topk(logits, slot_ends, out, TOPK, rows)
            _remap_compact_topk(out, gather["positions"], CANDIDATE_BLOCK)

        outs = super().baseline(
            positions=positions, cos_sin=cos_sin, ratio=1, topk_indices=out, select=select, **layer
        )
        return outs | {"topk_indices": out}
