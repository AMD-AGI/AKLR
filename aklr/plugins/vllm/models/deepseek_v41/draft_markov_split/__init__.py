# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash's DSpark draft Markov steps (vLLM's ``fused_markov.sample_sequential``) on a vocabulary split
over the TP ranks: one launch a rank, the ranks exchanging their bests inside it."""

from aklr.plugins.vllm.models.deepseek_v41.draft_markov_split.api import deepseek_v41_draft_markov_split

__all__ = ["deepseek_v41_draft_markov_split"]
