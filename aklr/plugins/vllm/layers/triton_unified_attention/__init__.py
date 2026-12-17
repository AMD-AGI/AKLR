# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""vLLM's TRITON_ATTN attention (``unified_attention``) of a request's new tokens over its paged cache, the
non-causal draft-block calls its split-K launch never takes included."""

from aklr.plugins.vllm.layers.triton_unified_attention.api import triton_unified_attention

__all__ = ["triton_unified_attention"]
