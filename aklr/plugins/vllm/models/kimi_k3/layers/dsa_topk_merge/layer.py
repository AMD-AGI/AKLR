# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The index of a DSA layer of Kimi-K3.1 under context parallel decode (DCP), where each GPU scores the keys
it holds and the GPUs merge their candidates.

vLLM does so inside a function of its own, which offers no way in at the merge. So a step with prefills runs
that function's part for Kimi-K3.1 here, with AKLR's merge where it has a kernel: one of every GPU, else one
of one GPU after vLLM's all-gather, else vLLM's. A step of decodes alone is vLLM's.
"""

from typing import Any

import torch
from vllm import envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed import get_dcp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.kernels.attention.dsa.dcp_indexer_rocm import (
    pack_dcp_candidates,
    select_dcp_candidates,
)
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata
from vllm.v1.attention.ops import rocm_aiter_mla_sparse as sparse
from vllm.v1.worker.workspace import current_workspace_manager

from aklr.core.runtime import select
from aklr.plugins.vllm.models.kimi_k3.choose import choose_kernel, tp_disable_reasons
from aklr.plugins.vllm.models.kimi_k3.layers.dsa_topk_merge.operator import (
    KimiK3DSATopkMerge,
    KimiK3DSATopkSelect,
)


class AklrTopkMerge:
    """vLLM's kimi_dcp_score_indexer, but for the merge of a step with prefills."""

    def __init__(self, vllm_config: Any) -> None:
        parallel = vllm_config.parallel_config
        # the merge of every GPU takes torch.distributed's default group as the DCP group
        self._is_whole = (
            not tp_disable_reasons(vllm_config)
            and parallel.decode_context_parallel_size == parallel.tensor_parallel_size
            and parallel.cp_kv_cache_interleave_size == 1
        )

    @eager_break_during_capture
    def index(
        self,
        hidden: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
        cache: torch.Tensor,
        out: torch.Tensor,
        scores: torch.Tensor,
        prefix: str,
        max_model_len: int,
        max_keys: int,
        rank: int,
        world: int,
        interleave: int,
    ) -> None:
        """Stores the keys k in cache and writes the tokens each row attends to into out."""
        metadata = get_forward_context().attn_metadata
        ours = metadata.get(prefix) if isinstance(metadata, dict) else None
        if ours is None or not ours.num_prefills or not _is_plain(ours):
            torch.ops.vllm.kimi_dcp_score_indexer(
                hidden,
                q,
                k,
                weights,
                cache,
                out,
                scores,
                prefix,
                max_model_len,
                max_keys,
                rank,
                world,
                interleave,
            )
            return
        # rocm_aiter_sparse_attn_indexer, as kimi_dcp_score_indexer calls it, but for _merge
        dim = q.shape[-1]
        out[: len(hidden)] = -1
        rows = ours.slot_mapping.shape[0]
        sparse.indexer_k_quant_and_cache_triton(
            k[:rows], cache, ours.slot_mapping, dim, "ue8m0", cache_layout="NORMAL"
        )
        self._index_prefills(q, weights, cache, out, ours, max_keys, rank, world, interleave)
        if ours.num_decodes:
            self._index_decodes(q, weights, cache, out, ours, max_model_len, rank, world, interleave)

    def _index_prefills(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        cache: torch.Tensor,
        out: torch.Tensor,
        metadata: DeepseekV32IndexerMetadata,
        max_keys: int,
        rank: int,
        world: int,
        interleave: int,
    ) -> None:
        keys, key_scales = current_workspace_manager().get_simultaneous(
            ((max_keys, q.shape[-1]), sparse.FP8_DTYPE), ((max_keys, 4), torch.uint8)
        )
        for chunk in metadata.prefill.chunks:
            rows = slice(chunk.token_start, chunk.token_end)
            chosen = out[rows]
            held = chunk.local_total_seq_lens
            if held == 0:
                chosen.fill_(-1)
                nothing = torch.empty((len(chosen), 0), dtype=torch.float32, device=q.device)
                self._merge(nothing, chosen, None, rank, world, interleave)
                continue
            if not chunk.skip_kv_gather:
                lengths = chunk.local_cu_seq_lens
                request = torch.searchsorted(lengths, torch.arange(held, device=q.device), right=True)
                sparse.cp_gather_indexer_k_quant_cache_triton(
                    cache,
                    keys[:held],
                    key_scales[:held],
                    chunk.block_table,
                    lengths,
                    token_to_seq=request.to(torch.int32) - 1,
                    cache_layout="NORMAL",
                )
            logits = sparse.rocm_fp8_mqa_logits(
                q[rows],
                (keys[:held], key_scales[:held].view(torch.float32)),
                weights[rows],
                chunk.cu_seqlen_ks,
                chunk.cu_seqlen_ke,
            )
            starts, ends, count = chunk.cu_seqlen_ks, chunk.cu_seqlen_ke, out.shape[1]
            if rocm_aiter_ops.is_indexer_top_k_supported(
                is_prefill=True,
                compress_ratio=1,
                num_rows=len(logits),
                max_valid_seq_len=chunk.max_seqlen_k,
                topk_tokens=count,
            ):
                sparse._launch_aiter_top_k_per_row_prefill(logits, starts, ends, chosen, count)
            else:
                torch.ops._C.top_k_per_row_prefill(
                    logits, starts, ends, chosen, len(logits), logits.stride(0), logits.stride(1), count
                )
            self._merge(logits, chosen, chunk.cu_seqlen_ks, rank, world, interleave)

    def _index_decodes(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        cache: torch.Tensor,
        out: torch.Tensor,
        metadata: DeepseekV32IndexerMetadata,
        max_model_len: int,
        rank: int,
        world: int,
        interleave: int,
    ) -> None:
        from vllm.model_executor.layers.sparse_attn_indexer import dcp_decode_logits_width

        decode, rows = metadata.decode, metadata.num_decode_tokens
        logits = sparse.rocm_fp8_paged_mqa_logits(
            q[:rows].reshape(decode.decode_lens.shape[0], -1, *q.shape[1:]),
            cache.unsqueeze(-2),
            weights[:rows],
            decode.seq_lens,
            decode.block_table,
            decode.schedule_metadata,
            max_model_len=dcp_decode_logits_width(max_model_len, world, interleave),
            cache_layout="NORMAL",
        )
        chosen, count = out[:rows], out.shape[1]
        if rocm_aiter_ops.is_indexer_top_k_supported(
            is_prefill=False,
            compress_ratio=1,
            num_rows=len(logits),
            max_valid_seq_len=metadata.max_seq_len,
            topk_tokens=count,
        ):
            rocm_aiter_ops.indexer_top_k_decode(logits, 1, decode.seq_lens.reshape(-1), chosen, count)
        else:
            torch.ops._C.top_k_per_row_decode(
                logits,
                rows // len(decode.seq_lens),
                decode.seq_lens,
                chosen,
                len(logits),
                logits.stride(0),
                logits.stride(1),
                count,
            )
        self._merge(logits, chosen, None, rank, world, interleave)

    def _merge(
        self,
        logits: torch.Tensor,
        chosen: torch.Tensor,
        row_starts: torch.Tensor | None,
        rank: int,
        world: int,
        interleave: int,
    ) -> None:
        """_merge_dcp_topk_global: the GPUs' candidates of each row, in chosen, become the row's tokens."""
        # not in a capture: there select gives a call it has not seen no kernel, and what a rank has seen
        # differs from rank to rank, as the columns of logits do
        if self._is_whole and not torch.cuda.is_current_stream_capturing():
            starts = row_starts
            if starts is None:
                starts = torch.zeros(len(chosen), dtype=torch.int32, device=chosen.device)
            call = (logits, chosen, starts.to(torch.int32).contiguous())
            # WORKAROUND: select, not a dispatcher: every GPU must pick alike, and vLLM's merge takes other
            # arguments. To go once select picks for all the GPUs of a DistOperator.
            choice = choose_kernel(KimiK3DSATopkMerge, call)
            if choice is not None:
                chosen.copy_(choice.run(*call))
                return
        packed = pack_dcp_candidates(logits, chosen, rank, world, interleave, row_starts)
        gathered = get_dcp_group().all_gather(packed, dim=1)
        # select, not a dispatcher: vLLM's function writes into chosen, the operator returns
        picked = None
        if not envs.VLLM_BATCH_INVARIANT:
            picked = select(KimiK3DSATopkSelect, (gathered, chosen.shape[1]), {})
        if picked is None:
            select_dcp_candidates(gathered, chosen)
        else:
            chosen.copy_(picked.run(gathered, chosen.shape[1]))


def _is_plain(metadata: DeepseekV32IndexerMetadata) -> bool:
    """Whether the step has what _index_prefills and _index_decodes leave out: neither padded decodes nor
    prefills split over the GPUs by query (ShardQ).
    """
    return (metadata.decode is None or not metadata.decode.requires_padding) and (
        metadata.prefill.shardq_gather_indices is None and metadata.prefill.shardq_split is None
    )
