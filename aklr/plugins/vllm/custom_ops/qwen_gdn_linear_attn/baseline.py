# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from types import SimpleNamespace
from typing import Any

import torch

from aklr.core.operator import Baseline


class ChunkGatedDeltaRuleBaseline(Baseline):
    """vLLM's ChunkGatedDeltaRule.forward with the Triton backend: forward_native, FLA's chunked kernels. For
    AITER's backend vLLM passes aiter_prefill_metadata, and the operator leaves the call to vLLM.
    """

    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        output_final_state: bool,
        cu_seqlens: torch.Tensor,
        chunk_indices: torch.Tensor,
        chunk_offsets: torch.Tensor,
        use_qk_l2norm_in_kernel: bool,
        core_attn_out: torch.Tensor | None = None,
        aiter_prefill_metadata: None = None,
    ) -> Any:
        # on use: AKLR also loads without vLLM
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import ChunkGatedDeltaRule

        return ChunkGatedDeltaRule.forward(
            _rule(),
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

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s: the tensors read once, o written, and the final states where returned."""
        read = sum(value.nbytes for value in inputs.values() if isinstance(value, torch.Tensor))
        written = inputs["v"].numel() * inputs["q"].element_size()
        if inputs["output_final_state"]:
            written += inputs["initial_state"].numel() * 4  # float32
        return {"GB/s": (read + written) / ms / 1e6}


@functools.cache
def _rule() -> Any:
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import ChunkGatedDeltaRule

    config = VllmConfig(additional_config={"gdn_prefill_backend": "triton"})
    config.model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace()
    )  # read for head sizes: Triton takes any
    with set_current_vllm_config(config):
        return ChunkGatedDeltaRule()
