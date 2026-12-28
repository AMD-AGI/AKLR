# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The front of an MLA or a DSA layer of Kimi-K3 under context parallel decode (DCP), one launch where AKLR
has a kernel: the attention residual before the attention, the attention's projections and norms, and every
GPU's query.

vLLM's MLAAttention takes such a query as mqa_q_prepared, and then leaves the KV cache's write to the caller.
"""

from typing import Any

import torch
from vllm import envs
from vllm.forward_context import in_piecewise_cudagraph
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.v1.attention.backends.mla.rocm_aiter_mla import AiterMLAImpl

from aklr.plugins.vllm.models.kimi_k3.choose import choose_kernel, tp_disable_reasons
from aklr.plugins.vllm.models.kimi_k3.layers.dcp_combine.layer import AklrKimiK3MLAWrapper
from aklr.plugins.vllm.models.kimi_k3.layers.dsa_sparse_mla.layer import (
    AklrKimiK3DSAWrapper,
    AklrKimiK3SparseMLAImpl,
)
from aklr.plugins.vllm.models.kimi_k3.layers.mla_front.operator import KimiK3DSAFront, KimiK3MLAFront


class AklrMLAFront:
    """The front of a decoder layer whose attention is an MLA or a DSA, and that attention."""

    def __init__(self, layer: Any, vllm_config: Any) -> None:
        self._layer = layer
        self._wrapper = layer.self_attn.mla_attn
        # the kernels take the ranks of torch.distributed's default group as those of the DCP group
        self._is_whole = (
            self._wrapper.mla_attn.impl.dcp_world_size == vllm_config.parallel_config.tensor_parallel_size
            and not tp_disable_reasons(vllm_config)
        )

    def run(
        self,
        positions: torch.Tensor,
        prefix: torch.Tensor,
        blocks: torch.Tensor,
        delta: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """o_proj's input; None where vLLM computes it, before anything is launched."""
        if delta is None or not self._is_the_operators():
            return None
        query_heads = self._query_heads(len(prefix))
        if query_heads is None:
            return None
        layer, wrapper = self._layer, self._wrapper
        call = (
            prefix,
            delta,
            blocks,
            layer.self_attention_res_norm.weight,
            layer.self_attention_res_proj.weight.squeeze(0),
            layer.input_layernorm.weight,
            wrapper.fused_qkv_a_proj.weight,
            wrapper.q_a_layernorm.weight,
            wrapper.kv_a_layernorm.weight,
            wrapper.q_b_proj.weight,
            wrapper.mla_attn.w_uk,
            layer.prev_valid_blocks,
            layer.is_block_write_layer,
            layer.input_layernorm.variance_epsilon,
            query_heads,
        )
        # WORKAROUND: select, not a dispatcher: every GPU must pick alike, and vLLM's front is part of its
        # layer's forward. To go once select picks for all the GPUs of a DistOperator.
        if wrapper.indexer is None:
            choice = choose_kernel(KimiK3MLAFront, call)
            if choice is None:
                return None
            query, kv, k_pe, gate = choice.run(*call)
        else:
            gated = (*call, wrapper.g_proj.weight)
            choice = choose_kernel(KimiK3DSAFront, gated)
            if choice is None:
                return None
            query, kv, k_pe, gate, q_c, x = choice.run(*gated)
            wrapper.indexer(x, q_c, positions, wrapper.indexer_rope_emb)
            wrapper.mla_attn.impl.record_logical_topk_ready()
        return self._attend(query, kv, k_pe.unsqueeze(1), gate)

    def _attend(
        self, query: torch.Tensor, kv: torch.Tensor, k_pe: torch.Tensor, gate: torch.Tensor
    ) -> torch.Tensor:
        wrapper, attention = self._wrapper, self._wrapper.mla_attn
        # as MLAAttention.prepare_mqa_query writes it
        torch.ops.vllm.unified_mla_kv_cache_update(
            kv, k_pe, attention.layer_name, attention.kv_cache_dtype, attention._k_scale
        )
        return wrapper.attend(  # type: ignore[no-any-return]  # untyped here
            gate,
            kv.new_empty(len(kv), wrapper.num_heads, wrapper.qk_head_dim),  # read for its rows and dtype
            kv,
            k_pe,
            output_shape=(len(kv), wrapper.num_heads * wrapper.v_head_dim),
            # a view that leaves out the repeated heads: AITER's attention finds them behind it
            mqa_q_prepared=query[:, : wrapper.num_heads * attention.impl.dcp_world_size],
        )

    def _query_heads(self, rows: int) -> int | None:
        """The heads of the query this step's attention reads; None for a step the front is not for."""
        # a piecewise graph is replayed for steps with prefills too, whose attention reads vLLM's query
        if in_piecewise_cudagraph():
            return None
        attention = self._wrapper.mla_attn
        metadata, _, kv_cache, slots = get_attention_context(attention.layer_name)
        if (
            metadata is None
            or slots is None
            or not kv_cache.numel()
            or metadata.num_prefills
            or not rows == metadata.num_decode_tokens == metadata.num_actual_tokens
            or getattr(metadata, "shardq", None) is not None
            or getattr(metadata, "dcp_gathered_context", None) is not None
        ):
            return None
        heads = int(self._wrapper.num_heads * attention.impl.dcp_world_size)
        if self._wrapper.indexer is not None:
            return heads
        decode = metadata.decode
        if decode is None or decode.varlen_q_rows is not None:
            return None
        return max(heads, int(decode.asm_decode_num_heads))

    def _is_the_operators(self) -> bool:
        """Whether what vLLM computes for this layer is what the operator does."""
        layer, wrapper, attention = self._layer, self._wrapper, self._wrapper.mla_attn
        if not self._is_whole or attention.w_uk is None or envs.VLLM_BATCH_INVARIANT:
            return False
        if wrapper.q_lora_rank is None:  # the query is one projection, without a norm
            return False
        projections = [wrapper.fused_qkv_a_proj, wrapper.q_b_proj]
        if wrapper.indexer is None:
            is_known = (
                isinstance(wrapper, AklrKimiK3MLAWrapper)
                and wrapper._qkv_gate_fused
                and not wrapper._fused_qk_prep
                and isinstance(attention.impl, AiterMLAImpl)
                and attention.kv_cache_dtype in ("fp8", "fp8_e4m3")
                and attention.impl.supports_quant_query_input
                and attention._q_scale_float == 1.0
            )
        else:
            is_known = (
                isinstance(wrapper, AklrKimiK3DSAWrapper)
                and wrapper.g_proj is not None
                and isinstance(attention.impl, AklrKimiK3SparseMLAImpl)
            )
            projections.append(wrapper.g_proj)
        norms = (layer.self_attention_res_norm, layer.input_layernorm)
        eps = {norm.variance_epsilon for norm in (*norms, wrapper.q_a_layernorm, wrapper.kv_a_layernorm)}
        return bool(
            is_known
            and len(eps) == 1
            and all(
                projection is not None
                and isinstance(projection.quant_method, UnquantizedLinearMethod)
                and projection.bias is None
                for projection in projections
            )
            and layer.self_attn.get_input_quant_key() is None
            and wrapper.rotary_emb is None
            and not wrapper.dcp_q_replicate
            and not attention.use_pcp
            and attention.hisparse_cache is None
            and attention.kv_sharing_target_layer_name is None
            and attention.q_pad_num_heads is None
            and not hasattr(attention.kv_b_proj, "apply_mla_absorbed_kv_b_lora")
        )
