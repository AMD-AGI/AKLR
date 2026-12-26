# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The merge under context parallel decode (DCP) of an MLA layer's or a DSA layer's attention of Kimi-K3 on
AMD GPUs, where each GPU attends over the keys it holds.

vLLM merges inside MLAAttention, through a function its MLADCPManager holds. Here the attention has AKLR's
manager, whose function runs a kernel of the merge, or, given the output gate, one of the merge, the
projection to the values and the gate. Where AKLR has no kernel for a call, vLLM's code runs.
"""

from typing import Any

import torch
from vllm.config import CacheConfig
from vllm.forward_context import in_piecewise_cudagraph
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.mla import MLAModules, MultiHeadLatentAttentionWrapper
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.utils import refill_derived
from vllm.models.kimi_k3.amd.mla import KimiK3MultiHeadLatentAttentionWrapper
from vllm.v1.attention.ops.dcp import (
    _V_UP_PROJ_FIRST_MIN_TOKENS,
    MLADCPManager,
    dcp_a2a_lse_reduce,
)

from aklr.plugins.vllm.models.kimi_k3.choose import choose_kernel, tp_disable_reasons
from aklr.plugins.vllm.models.kimi_k3.layers.dcp_combine.operator import (
    KimiK3DCPCombine,
    KimiK3DCPCombineGate,
)


class AklrMLADCPManager(MLADCPManager):  # type: ignore[misc]  # vLLM's class
    """vLLM's, but for the merge of outputs that are projected to the values with it."""

    v_up_proj_combine: Any  # vLLM's name of the merge MLAAttention calls

    def __init__(self, vllm_config: Any, **kwargs: Any) -> None:
        super().__init__(vllm_config=vllm_config, **kwargs)
        self._gate: torch.Tensor | None = None  # the gate of the call under way
        self._gated_rows = 0  # the first rows of its output that hold the gate
        # the kernels take the ranks of torch.distributed's default group as those of the DCP group
        is_whole = self.group.world_size == vllm_config.parallel_config.tensor_parallel_size
        if (
            self.v_up_proj_combine is not None
            and self.is_lse_base_on_e
            and is_whole
            and not tp_disable_reasons(vllm_config)
        ):
            self.v_up_proj_combine = self._combine

    def offer_gate(self, gate: torch.Tensor) -> None:
        """Hands the next merge the output gate, to be applied with it."""
        self._gate, self._gated_rows = gate, 0

    def take_gate(self) -> int:
        """How many of the output's first rows the merge since has applied the gate to: vLLM merges a step's
        decode rows, which come first, and may attend to its prefill rows without a merge.
        """
        self._gate = None
        return self._gated_rows

    def _combine(
        self,
        partials: torch.Tensor,
        lse: torch.Tensor,
        w_uv: torch.Tensor,
        out: torch.Tensor,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
    ) -> None:
        # WORKAROUND: select, not a dispatcher: every GPU must pick alike, and vLLM's merge takes other
        # arguments. To go once select picks for all the GPUs of a DistOperator.
        if self._gate is not None:
            gate = self._gate[: len(partials)]  # without a graph's padding, as out is
            gated = (partials, lse, w_uv, gate, seq_lens, query_start_loc, out)
            choice = choose_kernel(KimiK3DCPCombineGate, gated)
            if choice is not None:
                choice.run(*gated)
                self._gate, self._gated_rows = None, len(partials)
                return
        # vLLM's dcp_a2a_v_up_proj_lse_reduce, but for the merge
        rows, heads, latent = partials.shape
        values = out.view(rows, -1, w_uv.shape[-1])
        if rows < _V_UP_PROJ_FIRST_MIN_TOKENS:
            merged = partials.new_empty((rows, values.shape[1], latent))
            self._merge(partials, lse, seq_lens, query_start_loc, merged)
            first = self.group.rank_in_group * values.shape[1]
            own = w_uv[first : first + values.shape[1]]
            torch.bmm(merged.transpose(0, 1), own, out=values.transpose(0, 1))
            return
        projected = partials.new_empty((rows, heads, w_uv.shape[-1]))
        torch.bmm(partials.transpose(0, 1), w_uv, out=projected.transpose(0, 1))
        self._merge(projected, lse, seq_lens, query_start_loc, values)

    def _merge(
        self,
        partials: torch.Tensor,
        lse: torch.Tensor,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        call = (partials, lse, seq_lens, query_start_loc, out)
        choice = choose_kernel(KimiK3DCPCombine, call)
        if choice is None:
            dcp_a2a_lse_reduce(
                partials, lse, self.group, seq_lens=seq_lens, query_start_loc=query_start_loc, out=out
            )
        else:
            choice.run(*call)


class AklrMLAAttention(MLAAttention):  # type: ignore[misc]  # vLLM's class
    """vLLM's, but for the manager of its merge under DCP."""

    dcp_manager: Any  # vLLM's, None without DCP
    w_uk: torch.Tensor | None = None  # W_UK_T with its last two dimensions swapped, under DCP

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        vllm = self.dcp_manager
        if vllm is not None:
            # as MLAAttention.__init__ builds its own
            self.dcp_manager = AklrMLADCPManager(
                self._vllm_config,
                device=vllm.device,
                num_heads=vllm.num_heads,
                query_head_dim=vllm.query_head_dim,
                output_head_dim=vllm.output_head_dim,
                query_dtype=vllm.query_dtype,
                output_dtype=vllm.output_dtype,
                padded_num_heads=vllm.padded_num_heads,
                is_lse_base_on_e=vllm.is_lse_base_on_e,
                use_pcp=self.use_pcp,
            )

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        w_uk_t = getattr(self, "W_UK_T", None)
        if self.dcp_manager is not None and w_uk_t is not None:
            # refilled in place where the weights are loaded again: captured graphs hold its address
            refill_derived(self, "w_uk", w_uk_t.transpose(1, 2).contiguous())


class AklrMLAWrapper(MultiHeadLatentAttentionWrapper):  # type: ignore[misc]  # vLLM's class
    """vLLM's projections about an MLA, but for the class of the MLA inside and for the output gate, which the
    merge may apply.
    """

    attention_class: type[MLAAttention] = AklrMLAAttention

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        scale: float,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int | None,
        kv_lora_rank: int,
        mla_modules: MLAModules,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        # vLLM's MultiHeadLatentAttentionWrapper.__init__ as Kimi-K3's attentions call it, but for the class
        # of the attention inside and its backend
        torch.nn.Module.__init__(self)
        self.hidden_size = hidden_size
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.num_heads = num_heads
        self.fused_qkv_a_proj = mla_modules.fused_qkv_a_proj
        self.kv_a_proj_with_mqa = mla_modules.kv_a_proj_with_mqa
        self.q_a_layernorm = mla_modules.q_a_layernorm
        self.q_b_proj = mla_modules.q_b_proj
        self.q_proj = mla_modules.q_proj
        self.kv_a_layernorm = mla_modules.kv_a_layernorm
        self.kv_b_proj = mla_modules.kv_b_proj
        self.rotary_emb = mla_modules.rotary_emb
        self.o_proj = mla_modules.o_proj
        self.indexer = mla_modules.indexer
        self.indexer_rope_emb = mla_modules.indexer_rotary_emb
        self.is_sparse = mla_modules.is_sparse
        self.g_proj = mla_modules.g_proj
        self.skip_topk = False
        self.fuse_qkv_rmsnorm = False
        q_proj_layer = self.q_b_proj if self.q_lora_rank is not None else self.q_proj
        self.dcp_q_replicate = getattr(q_proj_layer, "qrep_active", False)
        if self.indexer is not None:
            self.topk_tokens = self.indexer.topk_tokens
            self.topk_indices_buffer = mla_modules.topk_indices_buffer

        self.mla_attn = self.attention_class(
            num_heads=self.num_heads,
            scale=scale,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            kv_b_proj=self.kv_b_proj,
            dcp_q_replicate=self.dcp_q_replicate,
            use_sparse=self.is_sparse,
            indexer=self.indexer,
            topk_indices_buffer=mla_modules.topk_indices_buffer,
            index_group_builder=mla_modules.index_group_builder,
            attn_backend=self._backend(cache_config),
        )
        indexer_op = getattr(self.indexer, "indexer_op", None)
        if indexer_op is not None and hasattr(indexer_op, "dense_mha_metadata_layer_name"):
            indexer_op.dense_mha_metadata_layer_name = ""
        self.prefix = prefix

    def _backend(self, cache_config: CacheConfig | None) -> Any:
        """The backend of the attention inside, None for the one MLAAttention picks."""
        return None

    def attend(self, gate: torch.Tensor | None, *args: Any, **kwargs: Any) -> torch.Tensor:
        """The attention inside, called with the rest, times the sigmoid of the gate."""
        manager = self.mla_attn.dcp_manager
        if gate is None or not isinstance(manager, AklrMLADCPManager) or in_piecewise_cudagraph():
            # a piecewise graph leaves the attention out: it runs at each replay, where no gate is offered
            out = self.mla_attn(*args, **kwargs)
            return out if gate is None else out * gate.sigmoid()
        manager.offer_gate(gate)
        out = self.mla_attn(*args, **kwargs)
        gated_rows = manager.take_gate()
        if gated_rows < len(out):
            out[gated_rows:] *= gate[gated_rows:].sigmoid()
        return out


class AklrKimiK3MLAWrapper(KimiK3MultiHeadLatentAttentionWrapper, AklrMLAWrapper):  # type: ignore[misc]  # vLLM's class
    """vLLM's projections about the MLA of an MLA layer, whose constructor calls AklrMLAWrapper's."""
