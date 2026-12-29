# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A Muse Spark decoder layer whose boundary after the attention is AKLR's."""

from typing import Any

import torch
from vllm import envs
from vllm.models.muse_spark.amd.model import (
    MuseSparkDecoderLayer,
    MuseSparkMoE,
    TokenShard,
    norm_residual_then_norm,
)
from vllm.models.muse_spark.common.layers import MuseSparkResidualStream

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.muse_spark.layers.attention_boundary import operator
from aklr.plugins.vllm.models.muse_spark.layers.moe.layer import AklrMuseSparkMoE, AklrMuseSparkTpMoE

# AKLR's MoE classes. A decoder layer is built with the first that has no reason against the server's config,
# else with vLLM's MuseSparkMoE.
MOES = (AklrMuseSparkTpMoE, AklrMuseSparkMoE)

# Above this hidden size vLLM's boundary is not one kernel: it rounds the post-norm to bf16 before the add
FUSED_BOUNDARY_MAX_HIDDEN = 8192


class AklrMuseSparkDecoderLayer(MuseSparkDecoderLayer):  # type: ignore[misc]  # vLLM's class
    """vLLM's decoder layer of the Muse Spark text model, the boundary after its attention served by AKLR."""

    def __init__(self, vllm_config: Any, prefix: str = "") -> None:
        super().__init__(vllm_config, prefix)
        self._attention_boundary = dispatcher(
            operator.MuseSparkAttentionBoundary,
            fallback=lambda branch, stream, *held: norm_residual_then_norm(
                MuseSparkResidualStream(
                    stream=stream, branch=branch, post_norm=self.post_attn_norm, connection=self.add_attn
                ),
                self.pre_ffn_norm,
                out_dtype=self.default_dtype,
            ),
        )

    def moe_cls(self, vllm_config: Any, layer_idx: int, prefix: str = "") -> MuseSparkMoE:
        """What vLLM's constructor calls to build the layer's MoE, vLLM's class there."""
        moe = next((moe for moe in MOES if not moe.config_disable_reasons(vllm_config)), MuseSparkMoE)
        return moe(vllm_config=vllm_config, layer_idx=layer_idx, prefix=prefix)

    def after_attention(
        self,
        stream: torch.Tensor,
        attn_out: torch.Tensor,
        shard: TokenShard | None = None,
    ) -> MuseSparkResidualStream:
        """vLLM's MuseSparkDecoderLayer.after_attention, but for the boundary's call."""
        ffn_in, stream = self._attention_boundary(
            attn_out,
            stream,
            # None until vLLM materializes them after loading: the call is then vLLM's
            getattr(self.add_attn, "alpha", None),
            getattr(self.add_attn, "beta", None),
            self.pre_ffn_norm.weight,
            self.post_attn_norm.variance_epsilon,
            self.pre_ffn_norm.variance_epsilon,
            self.pre_ffn_norm.fused_gain_center,
        )
        branch = self.feed_forward(ffn_in) if shard is None else self.feed_forward(ffn_in, shard)
        return MuseSparkResidualStream(
            stream=stream,
            branch=branch,
            post_norm=self.post_ffn_norm,
            connection=self.add_ffn,
        )

    @classmethod
    def config_disable_reasons(cls, vllm_config: Any) -> list[str]:
        """Reasons why this class does not support a server of this config."""
        config = vllm_config.model_config.hf_text_config
        reasons = []
        if envs.VLLM_BATCH_INVARIANT:
            reasons.append("VLLM_BATCH_INVARIANT is on")
        if config.hidden_size > FUSED_BOUNDARY_MAX_HIDDEN:
            reasons.append(
                f"the hidden size is {config.hidden_size}, over the {FUSED_BOUNDARY_MAX_HIDDEN} of vLLM's"
                " one-kernel boundary"
            )
        if vllm_config.model_config.dtype != torch.bfloat16:
            reasons.append(f"the model's dtype is {vllm_config.model_config.dtype}, not bf16")
        return reasons
