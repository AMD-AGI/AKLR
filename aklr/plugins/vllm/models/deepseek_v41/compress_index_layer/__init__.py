# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A DeepSeek-V4.1-Flash KV source of compress ratio 2 as one launch a rank (vLLM's mono decode's K1, ``_select``
and K2): its compressor and index keys, its index query, the top-512 of its keys by score, and the mono layer on
them, on one request's verify step."""

from aklr.plugins.vllm.models.deepseek_v41.compress_index_layer.api import (
    deepseek_v41_mono_compress_index_layer,
)

__all__ = ["deepseek_v41_mono_compress_index_layer"]
