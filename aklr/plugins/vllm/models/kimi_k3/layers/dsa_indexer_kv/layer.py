# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The indexer of a DSA layer of Kimi-K3.1 on AMD GPUs. Its key and its heads' weights are one launch, and the
GPUs' candidates of a step with prefills are merged (layers/dsa_topk_merge), where AKLR has a kernel.
"""

from typing import Any

import torch
from vllm import envs
from vllm.config import get_current_vllm_config
from vllm.distributed import get_dcp_group
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.models.kimi_k3.amd.dsa import KimiK3DSAIndexer

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.kimi_k3.layers.dsa_indexer_kv.operator import KimiK3DSAIndexerKV
from aklr.plugins.vllm.models.kimi_k3.layers.dsa_topk_merge.layer import AklrTopkMerge


class AklrKimiK3DSAIndexer(KimiK3DSAIndexer):  # type: ignore[misc]  # vLLM's class
    """vLLM's KimiK3DSAIndexer, but for wk_index and wv_index, which the operator computes together, and for
    the merge of the GPUs' candidates. The query, the scores and each GPU's own candidates are vLLM's.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._kv = dispatcher(KimiK3DSAIndexerKV, fallback=self._vllm_kv)
        self._merge = AklrTopkMerge(get_current_vllm_config())

    def forward(
        self,
        hidden_states: torch.Tensor,
        index_q_input: torch.Tensor | None,
        positions: torch.Tensor | None = None,
        rotary_emb: torch.nn.Module | None = None,
    ) -> torch.Tensor:
        # vLLM's, but for index_k, index_v and the operator called under DCP
        if index_q_input is None:
            # q_lora_rank is None: MultiHeadLatentAttention.forward_native
            # passes q_c=None, so the indexer query reads hidden_states.
            index_q_input = hidden_states
        index_q = self.wq_index(index_q_input)[0].view(-1, self.index_num_heads, self.index_head_dim)
        index_k, index_v = self._run_kv(hidden_states)
        index_k = self.k_index_norm(index_k)
        if self.use_fp4:
            dcp = get_dcp_group()
            torch.ops.vllm.kimi_fp4_indexer(
                index_q,
                index_k,
                index_v,
                self.k_cache.kv_cache,
                self.topk_indices_buffer,
                self.k_cache.prefix,
                self.max_model_len,
                dcp.rank_in_group,
                dcp.world_size,
                self.cp_interleave,
                self.indexer_weight_scale * self.index_softmax_scale,
                self.dcp_scores,
            )
            return self.topk_indices_buffer
        q_fp8, weights = self._quantize_index_q_and_weights(index_q, index_v)
        # Under a dummy run kv_cache is an empty placeholder and the op takes
        # its workspace-reservation path.
        indexer_op = self.indexer_op
        assert indexer_op is not None
        if self.dcp_scores is not None:
            # compiled code takes vLLM's op whole; AklrTopkMerge's Python it would trace
            is_compiling = torch.compiler.is_compiling()
            index = torch.ops.vllm.kimi_dcp_score_indexer if is_compiling else self._merge.index
            index(
                hidden_states,
                q_fp8,
                index_k,
                weights,
                self.k_cache.kv_cache,
                self.topk_indices_buffer,
                self.dcp_scores,
                self.k_cache.prefix,
                self.max_model_len,
                self.max_total_seq_len,
                indexer_op.dcp_rank,
                indexer_op.dcp_world_size,
                indexer_op._parallel_config.cp_kv_cache_interleave_size,
            )
            return self.topk_indices_buffer
        return indexer_op.forward_hip(hidden_states, q_fp8, index_k, weights)

    def _run_kv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        layers = (self.wk_index, self.wv_index)
        if not envs.VLLM_BATCH_INVARIANT and all(
            isinstance(layer.quant_method, UnquantizedLinearMethod) for layer in layers
        ):
            return self._kv(x, self.wk_index.weight, self.wv_index.weight)  # type: ignore[no-any-return]  # untyped here
        return self._vllm_kv(x)

    def _vllm_kv(self, x: torch.Tensor, *weights: Any, **named: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return self.wk_index(x)[0], self.wv_index(x)[0]
