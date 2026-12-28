# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The sparse MLA of a DSA layer of Kimi-K3.1 on AMD GPUs, with context parallel decode (DCP): each GPU holds
a part of the KV cache and attends over it for every GPU's heads.

vLLM builds it as a wrapper with an MLAAttention inside, whose backend names the class that attends. Here the
wrapper names AKLR's backend. In a step with prefills one kernel attends over this GPU's part. In a step of
decodes alone one chooses the tokens (layers/dsa_dcp_select), and AITER attends. In a step with many prefill
rows one kernel shares those rows out to the GPUs instead, each attending over the whole KV cache of its own.
Where AKLR has no kernel for a call, vLLM's code runs.
"""

from types import SimpleNamespace
from typing import Any

import torch
from vllm import envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import CacheConfig
from vllm.distributed import get_dcp_group
from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
    ROCMAiterMLASparseBackend,
    ROCMAiterMLASparseImpl,
    ROCMAiterMLASparseMetadata,
    _compact_dcp_indices,
    merge_dcp_scores,
)
from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view
from vllm.v1.attention.selector import get_attn_backend

from aklr.core.runtime import select
from aklr.plugins.vllm.models.kimi_k3.choose import choose_kernel, tp_disable_reasons
from aklr.plugins.vllm.models.kimi_k3.layers.dcp_combine.layer import AklrMLAAttention, AklrMLAWrapper
from aklr.plugins.vllm.models.kimi_k3.layers.dsa_dcp_select.operator import KimiK3DSADCPSelect
from aklr.plugins.vllm.models.kimi_k3.layers.dsa_sparse_mla.operator import (
    KimiK3DSASparseMLA,
    KimiK3DSATokenShard,
)

# KimiK3DSATokenShard's bounds on a step's requests and on the positions they hold in all
MAX_REQUESTS, MAX_POSITIONS = 64, 131072


class AklrKimiK3SparseMLAImpl(ROCMAiterMLASparseImpl):  # type: ignore[misc]  # vLLM's class
    """vLLM's, but for its attention under DCP."""

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: ROCMAiterMLASparseMetadata,
        layer: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        attended = None
        if (
            self.dcp_world_size > 1
            and not envs.VLLM_BATCH_INVARIANT
            and isinstance(q, torch.Tensor)
            and attn_metadata.attn_out_dtype == torch.bfloat16
        ):
            kv_rows, stride = flat_kv_row_view(kv_c_and_k_pe_cache, attn_metadata.block_size)
            kv_rows = kv_rows.view(torch.uint8)
            if attn_metadata.num_prefills:
                attended = self._attend_with_prefills(q, kv_rows, stride, attn_metadata)
            elif self.dcp_scores is not None:
                attended = self._attend_decodes(q, kv_rows, stride, attn_metadata)
        if attended is not None:
            return attended
        return super().forward_mqa(  # type: ignore[no-any-return]  # vLLM's
            q, kv_c_and_k_pe_cache, attn_metadata, layer
        )

    def _attend_with_prefills(
        self, q: torch.Tensor, kv_rows: torch.Tensor, stride: int, metadata: ROCMAiterMLASparseMetadata
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        rows = len(q)
        call = (
            q,
            kv_rows,
            self.topk_indices_buffer[:rows],
            metadata.req_id_per_token[:rows],
            metadata.block_table,
            self.dcp_world_size,
            self.dcp_rank,
            metadata.cp_kv_cache_interleave_size,
            metadata.block_size,
            stride,
            self.scale,
        )
        # select, not a dispatcher: vLLM's forward_mqa, which runs else, takes other arguments
        choice = select(KimiK3DSASparseMLA, call, {})
        return None if choice is None else choice.run(*call)

    def _attend_decodes(
        self, q: torch.Tensor, kv_rows: torch.Tensor, stride: int, metadata: ROCMAiterMLASparseMetadata
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # vLLM's, but for _merge_scores
        rows = len(q)
        scores = (
            get_dcp_group().all_gather(self.dcp_scores[:rows].view(torch.int32), dim=1).view(torch.float32)
        )
        token_pages = metadata._dcp_token_pages
        if token_pages is None or token_pages.shape[0] != rows:
            token_pages = metadata.block_table[metadata.req_id_per_token[:rows]]
            metadata._dcp_token_pages = token_pages
        packed, indptr = self._merge_scores(scores, token_pages, metadata.block_size, stride)
        output = q.new_empty((rows, q.shape[1], self.kv_lora_rank))
        lse = rocm_aiter_ops.triton_sparse_mla_fwd(
            q,
            kv_rows.unsqueeze(1),
            output,
            self.scale,
            indptr,
            packed,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            has_invalid=False,
            return_lse=True,
        )
        return output, lse

    def _merge_scores(
        self, scores: torch.Tensor, token_pages: torch.Tensor, block_size: int, stride: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """merge_dcp_scores: the KV rows each row attends to on this GPU, packed, and where a row's start."""
        rows = len(scores)
        local = self.topk_indices_buffer[:rows]
        call = (
            scores.view(rows, self.dcp_world_size, -1),
            local,
            token_pages,
            self.dcp_rank,
            block_size,
            stride,
        )
        # select, not a dispatcher: vLLM's merge_dcp_scores packs what it chooses, the operator does not
        choice = select(KimiK3DSADCPSelect, call, {})
        if choice is None:
            return merge_dcp_scores(  # type: ignore[no-any-return]  # vLLM's
                scores, local, token_pages, self.dcp_rank, self.dcp_world_size, block_size, stride
            )
        indptr, packed = _compact_dcp_indices(*choice.run(*call))
        return packed, indptr


class AklrKimiK3SparseMLABackend(ROCMAiterMLASparseBackend):  # type: ignore[misc]  # vLLM's class
    """vLLM's backend of the sparse MLA, but for the class that attends."""

    @staticmethod
    def get_impl_cls() -> type[AklrKimiK3SparseMLAImpl]:
        return AklrKimiK3SparseMLAImpl


class AklrKimiK3DSAAttention(AklrMLAAttention):
    """vLLM's, but for the prefill rows of a step that a kernel shares out to the GPUs."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # the kernel takes the ranks of torch.distributed's default group as those of the DCP group
        self._may_share_rows = (
            isinstance(self.impl, AklrKimiK3SparseMLAImpl)
            and self.impl.dcp_world_size == self._vllm_config.parallel_config.tensor_parallel_size
            and not tp_disable_reasons(self._vllm_config)
        )

    def forward_impl(
        self,
        q: torch.Tensor,
        k_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Any,
        output: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        is_plain = all(value is None for value in (*args, *kwargs.values())) and output.dtype == q.dtype
        if (
            is_plain
            and self._takes_step(attn_metadata)
            and self._attend_sharing_rows(q, kv_cache, attn_metadata, output)
        ):
            return output
        return super().forward_impl(  # type: ignore[no-any-return]  # vLLM's
            q, k_c_normed, k_pe, kv_cache, attn_metadata, output, *args, **kwargs
        )

    def _takes_step(self, metadata: Any) -> bool:
        """Whether the operator covers the step's prefills, from what is alike on every GPU."""
        return (
            self._may_share_rows
            and metadata is not None
            and 0 < metadata.num_prefills <= MAX_REQUESTS
            and metadata.prefill is not None  # without it vLLM leaves prefill_max_seq_len at 0, not measured
            and metadata.num_prefills * metadata.prefill_max_seq_len <= MAX_POSITIONS
            and metadata.cp_kv_cache_interleave_size == 1
            and getattr(metadata, "shardq", None) is None
            and not self._use_sparse_mha(metadata)
            # vLLM projects to the values with its merge, as the kernel does
            and self.W_UV_dcp is not None
            and not hasattr(self.kv_b_proj, "apply_mla_absorbed_kv_b_lora")
        )

    def _attend_sharing_rows(
        self, q: torch.Tensor, kv_cache: torch.Tensor, metadata: Any, output: torch.Tensor
    ) -> bool:
        """Writes the attention of the step into output, where a kernel takes its prefill rows."""
        rows, decode_rows, decodes = (
            metadata.num_actual_tokens,
            metadata.num_decode_tokens,
            metadata.num_decodes,
        )
        query = self._prepare_mqa_query(q[:rows], qrep_decode=False, gather_query=False)
        if isinstance(query, tuple):
            query = torch.cat(query, dim=-1)
        kv_rows, stride = flat_kv_row_view(kv_cache, metadata.block_size)
        call = (
            query[decode_rows:],
            kv_rows.view(torch.uint8),
            self.impl.topk_indices_buffer[decode_rows:rows],
            metadata.req_id_per_token[decode_rows:rows] - decodes,
            metadata.seq_lens[decodes:],
            metadata.block_table[decodes:],
            self.W_UV_dcp,
            metadata.block_size,
            stride,
            self.impl.scale,
            output[decode_rows:rows].view(rows - decode_rows, self.num_heads, self.v_head_dim),
        )
        # WORKAROUND: select, not a dispatcher: every GPU must pick alike, and vLLM's forward_impl takes other
        # arguments. To go once select picks for all the GPUs of a DistOperator.
        choice = choose_kernel(KimiK3DSATokenShard, call)
        if choice is None:
            return False
        if decode_rows:
            # as vLLM attends to a step's decodes where it shares out the prefill rows itself
            attended = self._forward_dcp_decode(
                query[:decode_rows], kv_cache, metadata, SimpleNamespace(num_decodes=decodes)
            )
            self._v_up_proj(attended, out=output[:decode_rows])
        choice.run(*call)
        return True


class AklrKimiK3DSAWrapper(AklrMLAWrapper):
    """The projections about the sparse MLA of a DSA layer."""

    attention_class = AklrKimiK3DSAAttention

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
        skip_o_proj: bool = False,
    ) -> torch.Tensor:
        # vLLM's as a DSA layer of Kimi-K3.1 runs it, which has no rotary embedding, but for the output gate,
        # which is there before the attention
        q_c = None
        if self.q_lora_rank is not None:
            qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]
            q_c, kv_lora = qkv_lora.split(
                [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim], dim=-1
            )
            q_c = self.q_a_layernorm(q_c)
            q_proj_layer, q_proj_input = self.q_b_proj, q_c
        else:
            kv_lora = self.kv_a_proj_with_mqa(hidden_states)[0]
            q_proj_layer, q_proj_input = self.q_proj, hidden_states
        kv_c, k_pe = kv_lora.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_c_normed = self.kv_a_layernorm(kv_c)
        q = q_proj_layer(q_proj_input)[0]
        heads = self.num_heads * (q_proj_layer.group_size if self.dcp_q_replicate else 1)
        q = q.view(-1, heads, self.qk_head_dim)
        self.indexer(hidden_states, q_c, positions, self.indexer_rope_emb)
        self.mla_attn.impl.record_logical_topk_ready()
        q_dcp_replicated = None
        if self.dcp_q_replicate:
            q_dcp_replicated, q = q, q_proj_layer._local_view(q)
        attn_out = self.attend(
            None if self.g_proj is None else self.g_proj(hidden_states)[0],
            q,
            kv_c_normed,
            k_pe.unsqueeze(1),
            output_shape=(len(hidden_states), self.num_heads * self.v_head_dim),
            q_dcp_replicated=q_dcp_replicated,
        )
        return attn_out if skip_o_proj else self.o_proj(attn_out)[0]

    def _backend(self, cache_config: CacheConfig | None) -> Any:
        # AKLR's where MLAAttention would pick the one it extends
        picked = get_attn_backend(
            self.kv_lora_rank + self.qk_rope_head_dim,
            torch.get_default_dtype(),
            "auto" if cache_config is None else cache_config.cache_dtype,
            use_mla=True,
            use_sparse=self.is_sparse,
            num_heads=self.num_heads,
        )
        return AklrKimiK3SparseMLABackend if picked is ROCMAiterMLASparseBackend else None
