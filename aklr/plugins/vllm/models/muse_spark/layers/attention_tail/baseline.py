# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.plugins.vllm.models.muse_spark.tp_baseline import MuseSparkTpBaseline, aiter_on, hold, rms_norm


class MuseSparkAttentionTailBaseline(MuseSparkTpBaseline):
    """vLLM's MuseSparkAttention.back, its all-reduce included, then its norm_residual_then_norm for the
    boundary after the attention, on modules that hold what the two read.
    """

    def run(
        self,
        attn: torch.Tensor,
        gate: torch.Tensor,
        stream: torch.Tensor,
        o_weight: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        pre_weight: torch.Tensor,
        o_eps: float,
        post_eps: float,
        pre_eps: float,
        pre_gain_center: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.model_executor.layers.linear import RowParallelLinear
            from vllm.models.muse_spark.amd.model import MuseSparkAttention, norm_residual_then_norm
            from vllm.models.muse_spark.common.layers import (
                MuseSparkNormPreservingResidualConnection,
                MuseSparkResidualStream,
                MuseSparkRMSNorm,
            )

            hidden, width = o_weight.shape
            ranks = torch.distributed.get_world_size()
            attention = MuseSparkAttention.__new__(MuseSparkAttention)  # its constructor takes a config
            torch.nn.Module.__init__(attention)
            attention.fuse_o_norm_gate, attention.defer_reduce = True, True
            attention.num_heads, attention.head_dim = attn.shape[1:]
            attention.rms_norm_eps = o_eps
            attention.o_proj = hold(
                self.built(
                    ("o_proj", hidden, width),
                    lambda: RowParallelLinear(
                        width * ranks, hidden, bias=False, reduce_results=False, params_dtype=o_weight.dtype
                    ),
                ),
                o_weight,
            )
            with torch.device("meta"):
                connection = MuseSparkNormPreservingResidualConnection(hidden)
            # as materialize_coefficients leaves it
            connection.alpha, connection.beta, connection._coefficients_ready = alpha, beta, True
            branch = MuseSparkAttention.back(attention, attn, gate)
            out, new_stream = norm_residual_then_norm(
                MuseSparkResidualStream(
                    stream=stream,
                    branch=branch,
                    post_norm=rms_norm(MuseSparkRMSNorm, None, hidden, post_eps, 1.0),
                    connection=connection,
                ),
                rms_norm(MuseSparkRMSNorm, pre_weight, hidden, pre_eps, pre_gain_center),
                out_dtype=attn.dtype,
            )
            return out, new_stream

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of a rank's output projection."""
        return {"TFLOPS": 2 * inputs["attn"].shape[0] * inputs["o_weight"].numel() / ms / 1e9}
