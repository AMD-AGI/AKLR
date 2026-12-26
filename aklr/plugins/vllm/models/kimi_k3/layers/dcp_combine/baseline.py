# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.plugins.vllm.models.kimi_k3.tp_baseline import KimiK3TpBaseline, aiter_on


class KimiK3DCPCombineBaseline(KimiK3TpBaseline):
    """vLLM's dcp_a2a_lse_reduce."""

    def run(
        self,
        partials: torch.Tensor,
        lse: torch.Tensor,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        # on use: AKLR also loads without vLLM
        from vllm.v1.attention.ops.dcp import dcp_a2a_lse_reduce

        dcp_a2a_lse_reduce(
            partials, lse, type(self).group, seq_lens=seq_lens, query_start_loc=query_start_loc, out=out
        )

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB of partials merged a second, every rank's."""
        return {"GB/s": inputs["partials"].numel() * 2 * dist.get_world_size() / ms / 1e6}


class KimiK3DCPCombineGateBaseline(KimiK3TpBaseline):
    """vLLM's dcp_a2a_v_up_proj_lse_reduce, then its product with the gate."""

    def run(
        self,
        partials: torch.Tensor,
        lse: torch.Tensor,
        w_uv: torch.Tensor,
        gate: torch.Tensor,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        with aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.v1.attention.ops.dcp import dcp_a2a_v_up_proj_lse_reduce

            merged = torch.empty_like(out)
            dcp_a2a_v_up_proj_lse_reduce(
                partials,
                lse,
                w_uv,
                merged,
                type(self).group,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
            )
            torch.mul(merged, gate.sigmoid(), out=out)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of a rank's projections."""
        return {"TFLOPS": 2 * len(inputs["partials"]) * inputs["w_uv"].numel() / ms / 1e9}
