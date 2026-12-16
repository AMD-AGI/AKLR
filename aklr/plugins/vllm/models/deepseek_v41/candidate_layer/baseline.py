# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs for its candidate source in a verify step with ``--monokernel``: deepseek_v41_mono_compress_index_
layer's baseline at ratio 1 (the compressor unpooled, no ring), its MQA logits writing the block scores and aiter's
top-2048 of them into the candidate pool (``_dense_decode`` with ``candidate_write``)."""

from aklr.plugins.vllm.models.deepseek_v41.compress_index_layer.baseline import CompressIndexLayerBaseline

__all__ = ["CandidateLayerBaseline"]


class CandidateLayerBaseline(CompressIndexLayerBaseline):
    ratio = 1
