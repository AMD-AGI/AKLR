# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from types import SimpleNamespace
from typing import Any

import torch

from aklr.core.operator import Baseline


class BailingLinearAttentionDecodeBaseline(Baseline):
    """vLLM's BailingMoELinearAttention._decode_infer on a layer holding only the call's tp_slope and on
    attn_metadata holding the call's state_indices_tensor_d, num_decode_tokens and num_decodes: the method
    reads nothing else of either when state_indices_tensor_d is one index a request.
    """

    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kv_cache: torch.Tensor,
        slope_rate: torch.Tensor,
        state_indices_tensor_d: torch.Tensor,
        num_decode_tokens: int,
        num_decodes: int,
    ) -> torch.Tensor:
        from vllm.model_executor.layers.mamba.linear.bailing_linear_attn import BailingMoELinearAttention

        layer = SimpleNamespace(tp_slope=slope_rate)
        attn_metadata = SimpleNamespace(
            state_indices_tensor_d=state_indices_tensor_d,
            num_decode_tokens=num_decode_tokens,
            num_decodes=num_decodes,
        )
        return BailingMoELinearAttention._decode_infer(layer, q, k, v, kv_cache, None, attn_metadata)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """The bytes of the decode tokens' q, k, v and output, and of their states read and written."""
        count = inputs["num_decode_tokens"]
        row_bytes = inputs["q"][:count].nbytes * 4  # q, k, v and out
        state_bytes = inputs["kv_cache"][0].nbytes * 2 * count
        return {"GB/s": (row_bytes + state_bytes) / ms / 1e6}
