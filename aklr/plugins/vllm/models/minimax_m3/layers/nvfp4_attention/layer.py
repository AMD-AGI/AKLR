# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The attention of a MiniMax-M3 decoder layer whose caches are NVFP4, in a step of decoding alone."""

from typing import Any

import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

from aklr.core.runtime import select
from aklr.plugins.vllm.models.minimax_m3.choose import choose_kernel
from aklr.plugins.vllm.models.minimax_m3.layers.nvfp4_attention.operator import (
    MiniMaxM3Nvfp4AttentionFront,
    MiniMaxM3Nvfp4IndexTopk,
    MiniMaxM3Nvfp4IndexTopkCp,
    MiniMaxM3Nvfp4SparseDecode,
)


class AklrMiniMaxM3Nvfp4Attention:
    """The attention of one layer from qkv_proj to o_proj. The front, the choice of blocks and the attention
    to them are each AKLR's where it has a kernel, else vLLM's code.

    select, where a block's call is otherwise a dispatcher's: vLLM's calls write into the layer's buffers,
    the operators return new tensors.
    """

    def __init__(self, layer: Any) -> None:
        self._layer = layer

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor | QuantizedActivation
    ) -> torch.Tensor | None:
        """What MiniMaxM3SparseAttention.forward returns; None where the step is vLLM's, before anything is
        launched.
        """
        layer, metadata = self._layer, self._decode_metadata(len(positions))
        if metadata is None or not layer._emits_o_proj_mxfp8():
            return None
        step, index = metadata
        slots = get_forward_context().slot_mapping
        qkv, _ = layer.qkv_proj(hidden_states)
        rows = (positions, slots[layer.layer_name], slots[layer.indexer.index_cache.prefix])
        front = None if layer.skip_index_topk else self._front(index, qkv, *rows)
        if front is None:
            q, index_q = layer._norm_rope_nvfp4_insert(qkv, *rows)
            topk_ids = None if layer.skip_index_topk else self._pick(index, index_q)
            if topk_ids is None and not layer.skip_index_topk:
                layer.indexer(index_q)
        else:
            q, topk_ids = front
        out_q, out_scale = self._attend(step.decode, q, topk_ids)
        output, _ = layer.o_proj(QuantizedActivation(out_q, out_scale, q.dtype, out_q.shape, kMxfp8Dynamic))
        return output  # type: ignore[no-any-return]  # vLLM's

    def _front(
        self,
        index: Any,
        qkv: torch.Tensor,
        positions: torch.Tensor,
        slot_mapping: torch.Tensor,
        index_slot_mapping: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        layer, impl = self._layer, self._layer.indexer.impl
        if self._is_shared(index):
            return None
        inputs = (
            qkv,
            positions,
            slot_mapping,
            index_slot_mapping,
            index.decode.block_table,
            index.decode.seq_lens,
            layer.q_norm.weight,
            layer.k_norm.weight,
            layer.index_q_norm.weight,
            layer.index_k_norm.weight,
            layer.rotary_emb.cos_sin_cache,
            layer.kv_cache,
            layer.indexer.index_cache.kv_cache,
            layer._k_scale.view(1),
            layer._v_scale.view(1),
            layer.num_heads,
            layer.num_idx_heads,
            index.decode.decode_query_len,
            impl.init_blocks,
            impl.local_blocks,
            layer.q_norm.variance_epsilon,
        )
        choice = select(MiniMaxM3Nvfp4AttentionFront, inputs, {})
        return None if choice is None else choice.run(*inputs)  # type: ignore[no-any-return]  # a kernel's

    def _pick(self, index: Any, index_q: torch.Tensor) -> torch.Tensor | None:
        indexer = self._layer.indexer
        inputs = (
            index_q.view(len(index_q), indexer.impl.num_index_heads, -1),
            indexer.index_cache.kv_cache,
            index.decode.block_table,
            index.decode.seq_lens,
            index.decode.decode_query_len,
            indexer.impl.init_blocks,
            indexer.impl.local_blocks,
        )
        if self._is_shared(index):
            choice = choose_kernel(MiniMaxM3Nvfp4IndexTopkCp, inputs)
        else:
            choice = select(MiniMaxM3Nvfp4IndexTopk, inputs, {})
        return None if choice is None else choice.run(*inputs)  # type: ignore[no-any-return]  # a kernel's

    def _attend(
        self, decode: Any, q: torch.Tensor, topk_ids: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The attention's output in MXFP8, of q with its heads apart or in one row. topk_ids None: the blocks
        are in vLLM's buffer.
        """
        layer, impl = self._layer, self._layer.impl
        buffer = layer.topk_indices_buffer[:, : len(q)]
        inputs = (
            q.view(len(q), impl.num_heads, impl.head_size),
            buffer if topk_ids is None else topk_ids,
            layer.kv_cache,
            decode.block_table,
            decode.seq_lens,
            layer._k_scale.view(1),
            layer._v_scale.view(1),
            decode.decode_query_len,
            impl.scale,
        )
        choice = select(MiniMaxM3Nvfp4SparseDecode, inputs, {})
        layers = get_forward_context().no_compile_layers.values()
        # a layer that picks no blocks takes those of the layer before it from the buffer
        if topk_ids is not None and (
            choice is None or any(getattr(other, "skip_index_topk", False) for other in layers)
        ):
            buffer.copy_(topk_ids)
        if choice is not None:
            return choice.run(*inputs)  # type: ignore[no-any-return]  # a kernel's
        width = impl.num_heads * impl.head_size
        out_q = q.new_empty((len(q), width), dtype=torch.float8_e4m3fn)
        out_scale = q.new_empty((len(q), width // 32), dtype=torch.uint8)
        impl.forward_decode_mxfp8(layer, q, layer.kv_cache, out_q, out_scale)
        return out_q, out_scale

    def _decode_metadata(self, rows: int) -> tuple[Any, Any] | None:
        """The metadata of the attention and of the index, where the step's rows are all of decoding requests.
        A piecewise graph is replayed for steps with a prefill too.
        """
        layer, context = self._layer, get_forward_context()
        metadata, slots = context.attn_metadata, context.slot_mapping
        if (
            not isinstance(metadata, dict)
            or not isinstance(slots, dict)
            or layer.layer_name not in slots  # vLLM measures its memory: there is no cache yet
            or context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE
        ):
            return None
        step, index = metadata[layer.layer_name], metadata[layer.indexer.index_cache.prefix]
        is_decode = all(
            part.num_prefills == 0 and part.num_decodes > 0 and part.num_decode_tokens == rows
            for part in (step, index)
        )
        return (step, index) if is_decode else None

    def _is_shared(self, index: Any) -> bool:
        """Whether vLLM shares the scoring of this step among the GPUs."""
        shared = self._layer.indexer.impl._decode_cp(index.num_decodes, index.decode.decode_query_len)
        return shared is not None
