# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The sparse attention (DSA) of a GLM-5.3 decoder layer: AKLR's in the place of sglang's
DeepseekV2AttentionMLA.
"""

from collections.abc import Callable
from typing import Any

import torch
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer, _broadcast_indexer_topk_from_rank0
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa.gfx950_fused_indexer import _WORKSPACES, _workspace_key
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, check_cuda_graph_backend
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_kv_layers,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import is_in_breakable_cuda_graph
from sglang.srt.models.deepseek_common.attention_forward_methods.forward_methods import AttnForwardMethod
from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm import (
    _fused_bmm_rope_cat_and_cache,
    _fused_rope_cat_and_cache,
    rocm_absorb_v_bmm,
)
from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA
from sglang.srt.runtime_context import get_lora, get_parallel
from sglang.srt.state_capturer.indexer_topk import maybe_capture_indexer_topk
from sglang.srt.utils import is_gfx95_supported

from aklr.core.logger import logger
from aklr.core.operator import Operator
from aklr.core.runtime import select
from aklr.plugins.sglang.models.glm53.dsa.attend.operator import Glm53DsaAttendPrefill, Glm53DsaAttendVerify
from aklr.plugins.sglang.models.glm53.dsa.attend.reference import SCALING
from aklr.plugins.sglang.models.glm53.dsa.layout import TOPK
from aklr.plugins.sglang.models.glm53.dsa.prepare.operator import (
    Glm53DsaPrepareIndexPrefill,
    Glm53DsaPrepareIndexVerify,
    Glm53DsaPreparePrefill,
    Glm53DsaPrepareVerify,
)
from aklr.plugins.sglang.models.glm53.dsa.select.operator import Glm53DsaSelectPrefill, Glm53DsaSelectVerify


def take_over(attention: DeepseekV2AttentionMLA) -> None:
    """Makes an attention that sglang has built AKLR's, unless the operators do not fit it. Its weights and
    settings stay as they are.
    """
    reasons = _disable_reasons(attention)
    if reasons:
        logger.info("the attention of GLM-5.3 is sglang's: %s", "; ".join(reasons), once=True, rank=0)
        return
    attention.__class__ = AklrGlm53DsaAttention
    indexer = attention.indexer
    if indexer is not None:
        indexer.__class__ = AklrGlm53DsaIndexer
        # sglang's kernel for the selection is then used for AKLR's index queries too
        weight = indexer.wq_b.weight
        indexer._hist_topk = _WORKSPACES.get(_workspace_key(weight.device, weight.dtype))


class AklrGlm53DsaAttention(DeepseekV2AttentionMLA):  # type: ignore[misc]  # sglang's class, not installed where lint runs
    """sglang's attention in three parts, each by AKLR's kernel for the call, or by sglang's code if there is
    none:

    - prepare: the queries, and the tokens' KV entries and index keys, which it writes to the caches
    - select: the KV entries each row attends, in the layers that select their own
    - attend: the attention over them and the output projection

    Each has an operator for prefill and one for verify, which decode and the draft model's steps use too.
    """

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: Any,
        forward_batch: Any,
        zero_allocator: Any,
        input_on_attn_tp_slices: bool = False,
        llama_4_scaling: torch.Tensor | None = None,
        prev_topk_indices: torch.Tensor | None = None,
    ) -> Any:
        reason = self._call_disable_reason(hidden_states, forward_batch, prev_topk_indices)
        if reason:
            logger.info("%s: a call is sglang's: %s", type(self).__name__, reason, once=True, rank=0)
            return super().forward(
                positions,
                hidden_states,
                forward_batch,
                zero_allocator,
                input_on_attn_tp_slices,
                llama_4_scaling,
                prev_topk_indices,
            )
        query, topk = self._prepare(
            positions, hidden_states, forward_batch, zero_allocator, prev_topk_indices
        )
        maybe_capture_indexer_topk(self.layer_id, topk)
        output = self._attend(forward_batch, query, topk)
        return output, topk if self.next_skip_topk else None

    def _prepare(
        self,
        positions: torch.Tensor,
        hidden_states: Any,
        forward_batch: Any,
        zero_allocator: Any,
        prev_topk_indices: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The queries [rows, heads, 576], and the KV entries each row attends [rows, 2048]: those an earlier
        layer selected, or in a layer that selects its own, those.
        """
        selects, is_prefill = self.should_run_indexer(prev_topk_indices), _is_prefill(forward_batch)
        operands = {
            # sglang's norm may give a tuple, which ends with the values not quantized
            "hidden_states": hidden_states[-1] if isinstance(hidden_states, tuple) else hidden_states,
            **_weights("qkv_a_proj", self.fused_qkv_a_proj_with_mqa),
            "q_a_layernorm_weight": self.q_a_layernorm.weight,
            "kv_a_layernorm_weight": self.kv_a_layernorm.weight,
            "rms_norm_eps": self.q_a_layernorm.variance_epsilon,
            **_weights("q_b_proj", self.q_b_proj),
            "w_kc": self.w_kc,
            "w_scale": self.w_scale,
            "positions": positions.contiguous(),
            "cos_cache": self.rotary_emb.cos_cache,
            "sin_cache": self.rotary_emb.sin_cache,
            "out_cache_loc": forward_batch.out_cache_loc.contiguous(),
            "kv_cache": self._kv_cache(),
        }
        operator: type[Operator]
        if selects:
            operator = Glm53DsaPrepareIndexPrefill if is_prefill else Glm53DsaPrepareIndexVerify
            indexer = self.indexer
            operands |= {
                **_weights("wq_b", indexer.wq_b),
                **_weights("wk", indexer.wk),
                "weights_proj_weight": indexer.weights_proj.weight,
                "k_norm_weight": indexer.k_norm.weight,
                "k_norm_bias": indexer.k_norm.bias,
                "k_norm_eps": indexer.k_norm.variance_epsilon,
                "index_k_cache": get_token_to_kv_pool().get_index_k_with_scale_buffer(layer_id=self.layer_id),
            }
        else:
            operator = Glm53DsaPreparePrefill if is_prefill else Glm53DsaPrepareVerify
        choice = select(operator, (), operands)
        if choice is None:
            return self._prepare_by_sglang(
                positions, hidden_states, forward_batch, zero_allocator, prev_topk_indices
            )
        if not selects:
            return choice.run(**operands), prev_topk_indices
        query, index_query, index_gates = choice.run(**operands)
        return query, self._select(forward_batch, index_query, index_gates)

    def _prepare_by_sglang(
        self,
        positions: torch.Tensor,
        hidden_states: Any,
        forward_batch: Any,
        zero_allocator: Any,
        prev_topk_indices: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """As _prepare. sglang's code selects by itself, with AklrGlm53DsaIndexer."""
        # In a prefill sglang's torch.compile would compile anew for each number of rows, which can hang.
        with torch.compiler.set_stance("force_eager" if _is_prefill(forward_batch) else "default"):
            q_pe, k_pe, absorbed, k_nope, *_, topk, _, q_nope = self.forward_absorb_rocm_prepare(
                positions, hidden_states, forward_batch, zero_allocator, None, prev_topk_indices
            )
        # sglang gives q_nope when it leaves q_nope @ w_kc to the kernel that writes the cache
        if q_nope is None:
            write, q = _fused_rope_cat_and_cache, absorbed
        else:
            write, q = _fused_bmm_rope_cat_and_cache, q_nope
        return write(self, q, q_pe, k_nope, k_pe, positions, forward_batch.out_cache_loc)[0], topk

    def _select(self, forward_batch: Any, query: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        """The KV entries each row attends [rows, 2048], by the index's queries and gates."""
        step = get_attn_backend().get_indexer_metadata(self.layer_id, forward_batch)
        operands = (forward_batch, self.layer_id, query, gates.unsqueeze(-1), step)
        if _is_prefill(forward_batch):
            topk = self.indexer._get_topk_ragged(False, *operands)
        else:
            topk = self.indexer._get_topk_paged(*operands)
        return _broadcast_indexer_topk_from_rank0(topk)

    def _attend(self, forward_batch: Any, query: torch.Tensor, topk: torch.Tensor) -> torch.Tensor:
        """This GPU's share of the layer's output."""

        def by_sglang() -> torch.Tensor:
            attended = get_attn_backend().forward(
                query, None, None, self.attn_mqa, forward_batch, save_kv_cache=False, topk_indices=topk
            )
            heads = attended.view(-1, self.num_local_heads, self.kv_lora_rank)
            return self.o_proj(rocm_absorb_v_bmm(self, heads))[0]

        return _run(
            Glm53DsaAttendPrefill if _is_prefill(forward_batch) else Glm53DsaAttendVerify,
            by_sglang,
            query=query,
            kv_cache=self._kv_cache(),
            topk_indices=topk,
            w_vc=self.w_vc,
            w_scale=self.w_scale,
            o_proj_weight=self.o_proj.weight,
            o_proj_weight_scale_inv=self.o_proj.weight_scale_inv,
        )

    def _kv_cache(self) -> torch.Tensor:
        return get_kv_layers().read(self.attn_mqa.layer_id).key()

    def _call_disable_reason(
        self, hidden_states: Any, forward_batch: Any, prev_topk_indices: torch.Tensor | None
    ) -> str | None:
        """Why the operators do not fit a call, None if they do."""
        rows = len(hidden_states[0] if isinstance(hidden_states, tuple) else hidden_states)
        if rows == 0:
            return "it has no rows"
        if is_in_breakable_cuda_graph():
            return "it is captured in a breakable CUDA graph"
        if _is_prefill(forward_batch) and not check_cuda_graph_backend(Phase.PREFILL, Backend.DISABLED):
            return "prefills run in CUDA graphs"
        # this also sets the attention backend of the call, which sglang's code reads
        if self.dispatch_attn_forward_method(forward_batch) is not AttnForwardMethod.MLA_ROCM or (
            self.should_run_indexer(prev_topk_indices)
            and self.indexer._should_skip_logits_computation(forward_batch)
        ):
            return "its contexts are so short that sglang attends all of them"
        if not self._skip_rope_for_dsa_tilelang_fused():
            return f"the attention backend is {self.current_attention_backend}, not dsa with triton"
        pool = get_token_to_kv_pool()
        if type(pool) is not DSATokenToKVPool:
            return f"the KV cache is a {type(pool).__name__}, not a DSATokenToKVPool"
        if self.attn_mqa.k_scale_float not in (None, 1.0):
            return "the checkpoint has a scale for the KV cache"
        step = get_attn_backend().get_indexer_metadata(self.layer_id, forward_batch)
        if not _selects_slots(step):
            return "it does not select slots of the KV cache"
        if len(step.get_seqlens_expanded()) != rows:
            return "its rows are not one token each"
        return None


class AklrGlm53DsaIndexer(Indexer):  # type: ignore[misc]  # sglang's class, not installed where lint runs
    """sglang's indexer whose selection, from the index queries on, is by AKLR's kernel for the call, or by
    sglang's code if there is none.
    """

    def _get_topk_paged(
        self, forward_batch: Any, layer_id: int, q_fp8: torch.Tensor, weights: torch.Tensor, metadata: Any
    ) -> torch.Tensor:
        """In verify, in decode and in the draft model's steps."""

        def by_sglang() -> torch.Tensor:
            return super(AklrGlm53DsaIndexer, self)._get_topk_paged(
                forward_batch, layer_id, q_fp8, weights, metadata
            )

        seq_lens = metadata.get_seqlens_expanded()
        if not _selects_slots(metadata) or len(seq_lens) != len(q_fp8):
            return by_sglang()
        return _run(
            Glm53DsaSelectVerify,
            by_sglang,
            index_query=q_fp8,
            index_gates=weights.squeeze(-1),
            index_k_cache=self._get_index_k_read_buffer(get_token_to_kv_pool(), layer_id),
            page_table=metadata.get_page_table_64(),
            seq_lens=seq_lens,
            rows_per_request=len(q_fp8) // len(metadata.get_seqlens_int32()),
        )

    def _get_topk_ragged(
        self,
        enable_dual_stream: bool,
        forward_batch: Any,
        layer_id: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        metadata: Any,
        topk_result: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """In a prefill."""

        def by_sglang() -> torch.Tensor:
            return super(AklrGlm53DsaIndexer, self)._get_topk_ragged(
                enable_dual_stream, forward_batch, layer_id, q_fp8, weights, metadata, topk_result
            )

        seq_lens = metadata.get_seqlens_expanded()
        if topk_result is not None or not _selects_slots(metadata) or len(seq_lens) != len(q_fp8):
            return by_sglang()
        return _run(
            Glm53DsaSelectPrefill,
            by_sglang,
            index_query=q_fp8,
            index_gates=weights.squeeze(-1),
            index_k_cache=self._get_index_k_read_buffer(get_token_to_kv_pool(), layer_id),
            page_table=metadata.get_logical_page_table(),
            seq_lens=seq_lens,
            row_to_request=metadata.get_token_to_batch_idx(),
        )


def _disable_reasons(attention: DeepseekV2AttentionMLA) -> list[str]:
    """Why the operators do not fit an attention as sglang built it in this server."""
    reasons = []
    parallel, indexer = get_parallel(), attention.indexer
    linears = [
        attention.fused_qkv_a_proj_with_mqa,
        attention.q_b_proj,
        attention.kv_b_proj,
        attention.o_proj,
        *([] if indexer is None else [indexer.wq_b, indexer.wk]),
    ]
    if not is_gfx95_supported():
        reasons.append("the GPU is not gfx950")
    if get_lora().enable_lora:
        reasons.append("LoRA is on")
    if parallel.attn_dcp_size != 1:
        reasons.append("the KV cache is spread over GPUs (decode context parallel)")
    if parallel.attn_cp_size != 1:
        reasons.append("the tokens of a prefill are spread over GPUs (context parallel)")
    if attention.kv_cache_dtype != "fp8_e4m3":
        reasons.append(f"the KV cache is {attention.kv_cache_dtype}, not fp8_e4m3")
    if any(getattr(linear, "weight_scale_inv", None) is None for linear in linears):
        reasons.append("a projection is not FP8 with a scale for each block of its weight")
    if attention.scaling != SCALING:
        reasons.append(f"its scores are scaled by {attention.scaling}, not {SCALING}")
    if attention.rotary_emb is None or attention.rotary_emb.is_neox_style:
        reasons.append("its rotary embedding is not interleaved")
    if indexer is not None:
        if not (type(indexer) is Indexer and indexer.use_gfx950_fused_indexer):
            reasons.append("its index is not that of sglang's fused kernels for gfx950")
        if indexer.index_topk != TOPK:
            reasons.append(f"a row attends {indexer.index_topk} KV entries, not {TOPK}")
    return reasons


def _run(operator: type[Operator], by_sglang: Callable[[], Any], **operands: Any) -> Any:
    """The operator's outputs by the kernel for these operands, or by sglang's code if there is none."""
    choice = select(operator, (), operands)
    return by_sglang() if choice is None else choice.run(**operands)


def _is_prefill(forward_batch: Any) -> bool:
    return forward_batch.forward_mode.is_extend_without_speculative()


def _selects_slots(step: Any) -> bool:
    """Whether the indexer selects slots of the KV cache, not places in a context."""
    return step.topk_transform_method == TopkTransformMethod.PAGED and not step.force_unfused_topk


def _weights(name: str, linear: Any) -> dict[str, torch.Tensor]:
    """An FP8 linear's weight and scales under the operators' names for them."""
    return {f"{name}_weight": linear.weight, f"{name}_weight_scale_inv": linear.weight_scale_inv}
