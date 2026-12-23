# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs for the stretch: MiniMaxM3SparseAttention._norm_rope_nvfp4_insert's launch, then its decode
indexer's scores and top-k (no context-parallel push)."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["M3Nvfp4NormRopeIndexTopkDecodeBaseline"]


class M3Nvfp4NormRopeIndexTopkDecodeBaseline(OpBaseline):
    def baseline(
        self,
        *,
        qkv,
        q_norm_weight,
        k_norm_weight,
        index_q_norm_weight,
        index_k_norm_weight,
        cos_sin_cache,
        positions,
        slot_mapping,
        index_slot_mapping,
        kv_cache,
        index_cache,
        k_scale,
        v_scale,
        block_table,
        seq_lens,
        init_blocks=0,
        local_blocks=1,
        max_seq_len=0,
        eps=1e-6,
        q_out=None,
        index_q_out=None,
        topk_idx=None,
    ):
        """vLLM's code for the stretch: its insert host, then its decode scorer into a buffer of the width its
        _new_score gives and its top 16. Nothing reimplemented; without vLLM this raises NotImplementedError. The
        outputs are its own tensors, none copied into a given buffer."""
        import torch

        try:
            from vllm.models.minimax_m3.amd.indexer_msa import _score_width
            from vllm.models.minimax_m3.amd.ops.index_topk_decode.host import (
                minimax_m3_index_topk_decode_indices,
            )
            from vllm.models.minimax_m3.amd.ops.norm_rope_nvfp4_insert.host import (
                minimax_m3_norm_rope_nvfp4_insert,
            )
            from vllm.models.minimax_m3.amd.ops.nvfp4_index_decode.host import (
                minimax_m3_nvfp4_index_score_decode,
            )
        except ImportError as e:
            raise NotImplementedError("needs vllm") from e
        n = qkv.shape[0]
        nkv = kv_cache.shape[1] // 2
        niq = 1 if index_q_out is None else index_q_out.shape[1]
        nq = qkv.shape[1] // 128 - 2 * nkv - niq - 1
        q = qkv.new_empty((n, nq * 128))
        index_q = qkv.new_empty((n, niq * 128), dtype=torch.float8_e4m3fn)
        minimax_m3_norm_rope_nvfp4_insert(
            qkv,
            q_norm_weight,
            k_norm_weight,
            index_q_norm_weight,
            index_k_norm_weight,
            cos_sin_cache,
            positions,
            slot_mapping,
            index_slot_mapping,
            kv_cache,
            index_cache,
            k_scale,
            v_scale,
            q,
            index_q,
            num_heads=nq,
            num_kv_heads=nkv,
            num_index_heads=niq,
            eps=float(eps),
        )
        max_seq_len = max_seq_len or int(seq_lens.max())
        score = torch.empty((niq, n, _score_width(max_seq_len, 128)), dtype=torch.float32, device=qkv.device)
        top = torch.empty((niq, n, 16), dtype=torch.int32, device=qkv.device)
        minimax_m3_nvfp4_index_score_decode(
            index_q.view(n, niq, 128),
            index_cache,
            score,
            block_table,
            seq_lens,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            query_len=8,
            max_seq_len=max_seq_len,
        )
        minimax_m3_index_topk_decode_indices(score, top, seq_lens, max_seq_len=max_seq_len, query_len=8)
        return {"q_out": q, "index_q_out": index_q, "topk_idx": top}
