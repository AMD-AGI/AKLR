# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash's candidate source (layer 20) as one launch a rank (vLLM's mono decode's K1, ``_select`` and
K2): its ratio-1 compressor and index keys, its index query, the top-512 of its keys by score, the candidate pool the
index consumers score, and the mono layer on them, on one request's verify step."""

from aklr.plugins.vllm.models.deepseek_v41.candidate_layer.api import deepseek_v41_mono_candidate_layer

__all__ = ["deepseek_v41_mono_candidate_layer"]
