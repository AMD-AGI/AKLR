# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs for a ratio-2 KV source in a verify step with ``--monokernel``: its mono decode runner's K1, the
selection between (``_select``: the compressor's GEMM and ``fused_save_compress_norm``, wk and
``rocm_mxfp4_indexer_k_store``, weights_proj, the indexer's wq_b in MXFP8, ``q_rope_mxfp4_quant``, the dense MQA
logits of the request's keys and the top-512) and K2.

The step's slot mappings and key bounds are vLLM's metadata, built once a step: made at a call's first sight of its
inputs, outside the timed launches."""

import torch

from aklr.plugins.vllm.models.deepseek_v41.compress_index_layer.reference import MAX_KEYS, RATIO
from aklr.plugins.vllm.models.deepseek_v41.index_layer.reference import (
    CANDIDATE_BLOCK,
    INDEX_DIM,
    INDEX_HEADS,
)
from aklr.plugins.vllm.models.deepseek_v41.mono_layer.baseline import MonoLayerBaseline
from aklr.plugins.vllm.models.deepseek_v41.mono_layer.reference import TOPK

__all__ = ["CompressIndexLayerBaseline"]

_EPS = 1e-20


class CompressIndexLayerBaseline(MonoLayerBaseline):
    ratio = RATIO

    def setup(self):
        super().setup()
        self.steps = {}

    def _step(self, positions, slots, token_to_req, comp_block_table, comp_page, index_block_table):
        """(the request's chunk bounds, the rows' compressed and index slots, their key bounds, the request's,
        logits, the top-k buffer, the rows' candidate block bounds and block scores) of a call's metadata."""
        tables = (positions, slots, token_to_req, comp_block_table, index_block_table)
        key = tuple((t.data_ptr(), t._version) for t in tables)
        if key not in self.steps:
            ratio, page, width = self.ratio, 128 // self.ratio, 2 * MAX_KEYS // self.ratio
            rows, device = positions.shape[0], positions.device
            i = positions.long() // ratio
            live = ((positions + 1) % ratio == 0) & (slots >= 0)
            comp = comp_block_table.long()[token_to_req.long(), i // comp_page] * comp_page + i % comp_page
            index = index_block_table.long()[0, i // page] * page + i % page
            lens = ((positions + 1) // ratio).int()
            self.steps[key] = (
                torch.tensor([0, rows], dtype=torch.int32, device=device),
                torch.where(live, comp, -1),
                torch.where(live, index, -1),
                lens,
                ((positions[-1:] + 1) // ratio).int(),
                torch.empty(rows, width, dtype=torch.float32, device=device),
                torch.empty(rows, TOPK, dtype=torch.int32, device=device),
                (lens + CANDIDATE_BLOCK - 1) // CANDIDATE_BLOCK,
                torch.empty(rows, width // CANDIDATE_BLOCK, dtype=torch.float32, device=device),
            )
        return self.steps[key]

    def baseline(
        self,
        *,
        positions,
        slots,
        token_to_req,
        cos_sin,
        comp_cache,
        comp_block_table,
        index_wqb,
        index_wqb_scale,
        index_weights_proj,
        index_k,
        index_block_table,
        comp_wkv_gate,
        comp_norm_weight,
        index_wk,
        index_k_norm_weight,
        comp_state=None,
        comp_state_slots=None,
        candidates=None,
        rows_per_request=6,
        topk_indices=None,
        **layer,
    ):
        """vLLM's (out, residual_out, post_out, comb_out, pre_out) and top-k (its buffer), the step's records, keys
        and ring rows written (ratio 2; ratio 1: no ring, the candidate pool into ``candidates``)."""
        from aiter.ops.triton.attention import pa_mqa_logits_mxfp4 as pa
        from vllm.model_executor.kernels.linear.mxfp8.rocm_block32_gemm import rocm_mxfp8_block32_gemm_quant
        from vllm.model_executor.layers.utils import rocm_unquantized_gemm
        from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import fused_save_compress_norm
        from vllm.v1.attention.ops.rocm_paged_mxfp4_indexer import (
            _topk,
            rocm_mxfp4_indexer_k_store,
            rocm_mxfp4_indexer_q_quant,
        )

        rows, ratio = positions.shape[0], self.ratio
        qsl, comp_slots, index_slots, lens, context, logits, out, block_ends, block_scores = self._step(
            positions, slots, token_to_req, comp_block_table, comp_cache.shape[1], index_block_table
        )
        pool = {}
        if candidates is not None:
            pool = {
                "calc_block_scores": True,
                "block_scores": block_scores,
                "candidate_block_size": CANDIDATE_BLOCK,
            }
        scale = index_wqb_scale.view(torch.float8_e8m0fnu)
        keys = index_k[:, :, 0]

        def select(normed, qr):
            kv_score = torch.mm(normed, comp_wkv_gate.T, out_dtype=torch.float32)
            latent = torch.empty(rows, 512, dtype=torch.bfloat16, device=normed.device)
            # ratio 1 has no ring: the compressor's state metadata is the main cache's slot mapping alone
            ring = (comp_slots, None, None) if comp_state is None else (comp_state_slots, qsl, token_to_req)
            fused_save_compress_norm(
                kv_score, positions, None if comp_state is None else comp_state[:, :, 0], *ring, comp_norm_weight,
                _EPS, ratio, latent, kv_cache=comp_cache[:, :, 0], kv_slot_mapping=comp_slots, cos_sin_cache=cos_sin,
            )  # fmt: skip
            k_pre = rocm_unquantized_gemm(None, latent, index_wk)
            rocm_mxfp4_indexer_k_store(
                k_pre, positions, cos_sin, index_k_norm_weight, _EPS, keys, index_slots, ratio, True,
                num_heads=INDEX_HEADS,
            )  # fmt: skip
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
            pa.paged_mxfp4_mqa_logits(
                q4.view(1, rows, INDEX_HEADS, -1),
                q_scale.view(torch.uint8).view(1, rows, INDEX_HEADS, -1),
                index_k,
                w,
                context,
                index_block_table,
                logits.shape[1],
                out_logits=logits,
                clean_logits=False,
                row_ends=lens,
                **pool,
            )
            if candidates is not None:
                _topk(block_scores, block_ends, candidates, candidates.shape[1])
            _topk(logits, lens, out, TOPK, rows)

        outs = super().baseline(
            positions=positions,
            slots=slots,
            token_to_req=token_to_req,
            cos_sin=cos_sin,
            comp_cache=comp_cache,
            comp_block_table=comp_block_table,
            ratio=ratio,
            topk_indices=out,
            select=select,
            **layer,
        )
        return outs | {"topk_indices": out}
