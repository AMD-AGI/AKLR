# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Baseline


class KimiK3AttnResBaseline(Baseline):
    """vLLM's attn_res."""

    def run(
        self,
        prefix: torch.Tensor,
        blocks: torch.Tensor,
        norm_weight: torch.Tensor,
        qk_weight: torch.Tensor,
        num_blocks: int,
        write_block: bool,
        eps: float,
        output_norm_eps: float,
        delta: torch.Tensor | None = None,
        output_norm_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # on use: AKLR also loads without vLLM
        from vllm.models.kimi_k3.amd.ops.attn_res import attn_res

        return attn_res(  # type: ignore[no-any-return]  # vLLM's
            prefix,
            delta,
            blocks,
            norm_weight,
            qk_weight,
            output_norm_weight,
            num_blocks,
            num_blocks if write_block else -1,
            eps,
            output_norm_eps,
        )

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s of the rows mixed."""
        return {"GB/s": (inputs["num_blocks"] + 1) * inputs["prefix"].nbytes / ms / 1e6}


class KimiK3AttnResFp8Baseline(Baseline):
    """vLLM's attn_res with its FP8 output."""

    def run(
        self,
        prefix: torch.Tensor,
        blocks: torch.Tensor,
        norm_weight: torch.Tensor,
        qk_weight: torch.Tensor,
        num_blocks: int,
        write_block: bool,
        eps: float,
        output_norm_eps: float,
        delta: torch.Tensor | None = None,
        output_norm_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # on use: AKLR also loads without vLLM
        from vllm.models.kimi_k3.amd.ops.attn_res import attn_res

        return attn_res(  # type: ignore[no-any-return]  # vLLM's
            prefix,
            delta,
            blocks,
            norm_weight,
            qk_weight,
            output_norm_weight,
            num_blocks,
            num_blocks if write_block else -1,
            eps,
            output_norm_eps,
            quant_dtype=torch.float8_e4m3fn,
        )

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s of the rows mixed."""
        return {"GB/s": (inputs["num_blocks"] + 1) * inputs["prefix"].nbytes / ms / 1e6}
