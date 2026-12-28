# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The sparse attention of a MiniMax-M3 decoder layer."""

from typing import Any

import torch
from vllm import envs
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.models.minimax_m3.amd.model import MiniMaxM3SparseAttention

from aklr.core.runtime import select
from aklr.plugins.vllm.models.minimax_m3.layers.nvfp4_attention.layer import AklrMiniMaxM3Nvfp4Attention
from aklr.plugins.vllm.models.minimax_m3.layers.sparse_attention.operator import MiniMaxM3SparseDecode


class AklrMiniMaxM3SparseAttention(MiniMaxM3SparseAttention):  # type: ignore[misc]  # vLLM's class
    """vLLM's sparse attention of MiniMax-M3, with a step of decoding requests alone served by AKLR where it
    has a kernel, from the index's scores to the attention's output. The rest is vLLM's.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._nvfp4 = AklrMiniMaxM3Nvfp4Attention(self) if self.use_nvfp4_kv else None

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor | QuantizedActivation
    ) -> torch.Tensor:
        """vLLM's MiniMaxM3SparseAttention.forward."""
        output = None if self._nvfp4 is None else self._nvfp4.forward(positions, hidden_states)
        if output is None:
            return super().forward(positions, hidden_states)  # type: ignore[no-any-return]  # vLLM's
        return output

    def _run_attention(
        self,
        query: torch.Tensor,
        index_query: torch.Tensor | None,
        output: torch.Tensor | None,
        out_q: torch.Tensor | None = None,
        out_scale: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """vLLM's MiniMaxM3SparseAttention._run_attention."""
        context = get_forward_context()
        metadata = context.attn_metadata
        # A piecewise graph runs vLLM's attention outside of it at every replay.
        if (
            index_query is not None
            and out_q is None
            and isinstance(metadata, dict)
            and context.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
            and self._is_the_operator()
            # a kernel leaves vLLM's buffer of the blocks picked as it was: no layer may read it after
            and not any(
                getattr(layer, "skip_index_topk", False) for layer in context.no_compile_layers.values()
            )
        ):
            step, index = metadata[self.layer_name], metadata[self.indexer.index_cache.prefix]
            rows = step.num_decode_tokens
            if step.num_prefills == 0 and rows > 0 and index.num_decode_tokens == rows:
                decode, impl = step.decode, self.impl
                inputs = (
                    query[:rows].view(-1, impl.num_heads, impl.head_size),
                    index_query[:rows].view(rows, -1),
                    self.indexer.impl.index_cache.kv_cache,
                    *self.get_aiter_sparse_pa_kv_cache(),
                    index.decode.block_table,
                    decode.block_table,
                    decode.seq_lens,
                    self._k_scale.view(1),
                    self._v_scale.view(1),
                    decode.decode_query_len,
                    impl.scale,
                )
                # select, where a block's call is otherwise a dispatcher's: vLLM's call takes the step's own
                # tensors, not the operator's
                choice = select(MiniMaxM3SparseDecode, inputs, {})
                if choice is not None:
                    out, _ = choice.run(*inputs)
                    if output is None or out.numel() == output.numel():
                        return out.view_as(query)
                    output[:rows].copy_(out.view(rows, *output.shape[1:]))
                    return output
        return super()._run_attention(query, index_query, output, out_q, out_scale)  # type: ignore[no-any-return]  # vLLM's

    def _is_the_operator(self) -> bool:
        """Whether this layer picks its blocks and attends as the operator does."""
        if envs.VLLM_BATCH_INVARIANT:
            return False
        if not self.use_aiter_sparse_pa or not self.indexer_emits_table or self.indexer_cp:
            return False
        indexer, impl = self.indexer.impl, self.impl
        heads = (impl.num_kv_heads, indexer.num_index_heads, impl.head_size, indexer.index_head_dim)
        choice = (indexer.topk_blocks, indexer.block_size, indexer.init_blocks, indexer.local_blocks)
        return (
            bool(impl.use_fp8_kv)
            and heads == (1, 1, 128, 128)
            and choice == (16, 128, 0, 1)
            and indexer.score_type == "max"
        )
