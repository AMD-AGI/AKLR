# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA attention of a prefill under DCP in vLLM 0.35.0 (``MLAAttention.forward_impl``'s MQA stretch),
sharded by token over the DCP group."""

from aklr.plugins.vllm.models.kimi_k3.dsa_token_shard.api import kimi_k3_vllm_dsa_token_shard_attn

__all__ = ["kimi_k3_vllm_dsa_token_shard_attn"]
