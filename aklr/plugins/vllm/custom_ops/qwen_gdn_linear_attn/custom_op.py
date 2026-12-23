# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import ChunkGatedDeltaRule

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.custom_ops import vllm_custom_op
from aklr.plugins.vllm.custom_ops.qwen_gdn_linear_attn import operator


@vllm_custom_op(
    target="vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn.ChunkGatedDeltaRule", version="==0.35.0"
)
class AklrChunkGatedDeltaRule(ChunkGatedDeltaRule):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's ChunkGatedDeltaRule with its forward served by AKLR: the kernel picked for a call, else
    vLLM's own, the backend its __init__ chose.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        # by the operator's names: the dispatcher may pass the optional inputs by name
        def original(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            g: torch.Tensor,
            beta: torch.Tensor,
            initial_state: torch.Tensor,
            output_final_state: bool,
            cu_seqlens: torch.Tensor | None,
            chunk_indices: torch.Tensor | None,
            chunk_offsets: torch.Tensor | None,
            use_qk_l2norm_in_kernel: bool,
            core_attn_out: torch.Tensor | None = None,
            aiter_prefill_metadata: object | None = None,
        ) -> Any:
            return ChunkGatedDeltaRule.forward(
                self,
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=initial_state,
                output_final_state=output_final_state,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                chunk_offsets=chunk_offsets,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                core_attn_out=core_attn_out,
                aiter_prefill_metadata=aiter_prefill_metadata,
            )

        self._dispatch = dispatcher(operator.ChunkGatedDeltaRule, fallback=original)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        output_final_state: bool,
        cu_seqlens: torch.Tensor | None = None,
        chunk_indices: torch.Tensor | None = None,
        chunk_offsets: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        core_attn_out: torch.Tensor | None = None,
        aiter_prefill_metadata: object | None = None,
    ) -> Any:
        result = self._dispatch(
            q,
            k,
            v,
            g,
            beta,
            initial_state,
            output_final_state,
            cu_seqlens,
            chunk_indices,
            chunk_offsets,
            use_qk_l2norm_in_kernel,
            core_attn_out,
            aiter_prefill_metadata,
        )
        # vLLM always returns the pair, even when the final state is omitted.
        if isinstance(result, tuple):
            return (result[0], None) if len(result) == 1 else result
        return result, None
