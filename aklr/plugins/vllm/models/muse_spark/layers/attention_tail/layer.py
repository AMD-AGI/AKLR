# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A Muse Spark decoder layer in a server of several GPUs, the end of its attention and the boundary after it
one block of AKLR's.
"""

from typing import Any

import torch
from vllm.models.muse_spark.amd.model import TokenShard, norm_residual_then_norm
from vllm.models.muse_spark.common.layers import MuseSparkResidualStream

from aklr.plugins.vllm.models.muse_spark.layers.attention_boundary.layer import AklrMuseSparkDecoderLayer
from aklr.plugins.vllm.models.muse_spark.layers.attention_tail.operator import MuseSparkAttentionTail
from aklr.plugins.vllm.models.muse_spark.ranks import select_on_every_rank, tp_disable_reasons


class AklrMuseSparkTpDecoderLayer(AklrMuseSparkDecoderLayer):
    """AklrMuseSparkDecoderLayer, with the attention's end, its all-reduce and the boundary after it as one
    call where that has a kernel, picked on every GPU alike; else vLLM's end of the attention, then the
    boundary as AklrMuseSparkDecoderLayer runs it. The block crosses the attention's class, so the layer
    has a forward.
    """

    def forward(
        self,
        positions: torch.Tensor,
        x: MuseSparkResidualStream | torch.Tensor,
        shard: TokenShard | None = None,
    ) -> MuseSparkResidualStream:
        """vLLM's MuseSparkDecoderLayer.forward, with MuseSparkAttention.forward written out."""
        attention = self.self_attn
        if shard is not None or not attention.fuse_o_norm_gate:
            return super().forward(positions, x, shard)
        if isinstance(x, torch.Tensor):
            stream = x
            attn_input = attention.pre_qkv_proj_norm(stream, out_dtype=self.default_dtype)
        else:
            attn_input, stream = norm_residual_then_norm(
                x, attention.pre_qkv_proj_norm, out_dtype=self.default_dtype
            )
        assert stream.dtype == self.residual_dtype
        qkv, _ = attention.qkv_proj(attn_input)
        q, k, v, gate = attention._qk_norm_rope_kv_insert(qkv, positions)
        # Withhold k/v so the attention layer does not rewrite the KV cache.
        if attention.fused_qk_norm_rope_kv_insert:
            attn_output = attention.attn(q, None, None)
        else:
            attn_output = attention.attn(q, k, v)
        heads = (-1, attention.num_heads, attention.head_dim)
        inputs = (
            attn_output.reshape(heads),
            gate.reshape(heads),
            stream,
            attention.o_proj.weight,
            # None until vLLM materializes them after loading: the call is then vLLM's
            getattr(self.add_attn, "alpha", None),
            getattr(self.add_attn, "beta", None),
            self.pre_ffn_norm.weight,
            attention.rms_norm_eps,
            self.post_attn_norm.variance_epsilon,
            self.pre_ffn_norm.variance_epsilon,
            self.pre_ffn_norm.fused_gain_center,
        )
        # select, where a block's call is otherwise a dispatcher's: vLLM's end of the attention goes on to
        # AKLR's boundary, which takes the reduced output this operator does not give
        choice = select_on_every_rank(MuseSparkAttentionTail, inputs)
        if choice is None:
            return self.after_attention(stream, attention.back(attn_output, gate))
        ffn_in, stream = choice.run(*inputs)
        return MuseSparkResidualStream(
            stream=stream,
            branch=self.feed_forward(ffn_in),
            post_norm=self.post_ffn_norm,
            connection=self.add_ffn,
        )

    @classmethod
    def config_disable_reasons(cls, vllm_config: Any) -> list[str]:
        """As AklrMuseSparkDecoderLayer's, and those the GPUs cannot compute together for."""
        reasons = super().config_disable_reasons(vllm_config) + tp_disable_reasons(vllm_config)
        if vllm_config.lora_config is not None:
            reasons.append("LoRA is on")
        return reasons
