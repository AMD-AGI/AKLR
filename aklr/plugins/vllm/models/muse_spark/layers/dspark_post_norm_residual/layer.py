# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A layer of Muse Spark's DSpark draft whose two post-norms and gated adds are AKLR's, in the drafts it is
written for: post_attn_norm into add_attn, and post_ffn_norm into add_ffn.
"""

from typing import Any

import torch
from vllm.models.muse_spark.amd.dspark import MuseSparkDSparkDecoderLayer

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.muse_spark.layers.dspark_post_norm_residual import operator


class AklrMuseSparkDSparkDecoderLayer(MuseSparkDSparkDecoderLayer):  # type: ignore[misc]  # vLLM's class
    """vLLM's DSpark draft layer, each sublayer's output into the residual stream served by AKLR: the kernel
    picked for a call, else vLLM's post-norm and add. The norms before the sublayers and the sublayers are
    vLLM's.
    """

    def __init__(self, vllm_config: Any, prefix: str = "") -> None:
        super().__init__(vllm_config, prefix)
        self._after_attention = dispatcher(
            operator.MuseSparkDSparkPostNormResidual,
            fallback=lambda branch, stream, *held: self.add_attn(
                stream=stream, branch=self.post_attn_norm(branch)
            ),
        )
        self._after_feed_forward = dispatcher(
            operator.MuseSparkDSparkPostNormResidual,
            fallback=lambda branch, stream, *held: self.add_ffn(
                stream=stream, branch=self.post_ffn_norm(branch)
            ),
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, None]:
        """vLLM's MuseSparkDSparkDecoderLayer.forward, but for the two post-norm and add calls."""
        stream = hidden_states.to(self.residual_dtype)
        attn_out = self.self_attn(
            positions=positions,
            # Round to the draft compute dtype before each trained input norm.
            hidden_states=self.self_attn.pre_qkv_proj_norm(
                stream.to(self.default_dtype), out_dtype=self.default_dtype
            ),
        )
        stream = self._after_attention(
            attn_out, stream, *_post_norm_residual_args(self.post_attn_norm, self.add_attn)
        )
        ffn_out = self.feed_forward(self.pre_ffn_norm(stream.to(self.default_dtype)))
        stream = self._after_feed_forward(
            ffn_out, stream, *_post_norm_residual_args(self.post_ffn_norm, self.add_ffn)
        )
        return stream, None

    @classmethod
    def config_disable_reasons(cls, vllm_config: Any) -> list[str]:
        """Reasons why this class does not support a draft of this config, such as "the draft's residual
        stream is torch.bfloat16, not float32". With any, the draft is built of vLLM's
        MuseSparkDSparkDecoderLayer.
        """
        config = vllm_config.model_config.hf_config
        reasons = []
        if not config.use_residual_gate:
            reasons.append("the draft has no residual gate (use_residual_gate is off)")
        if config.residual_dtype != torch.float32:
            reasons.append(f"the draft's residual stream is {config.residual_dtype}, not float32")
        if vllm_config.model_config.dtype != torch.bfloat16:
            reasons.append(f"the draft's dtype is {vllm_config.model_config.dtype}, not bf16")
        return reasons


def _post_norm_residual_args(norm: Any, add: Any) -> tuple[Any, ...]:
    """What the operator takes of a post-norm and its add, after the branch and the stream."""
    return (
        # None until vLLM materializes them after loading: the call is then vLLM's
        getattr(add, "alpha", None),
        getattr(add, "beta", None),
        norm.variance_epsilon,
        norm.fused_gain_center,
        norm.applies_weight_before_norm and norm.has_weight,
        norm.weight,
    )
