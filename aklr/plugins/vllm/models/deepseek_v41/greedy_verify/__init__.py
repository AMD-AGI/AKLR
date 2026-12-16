# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The verify tail of a greedy DSpark step (vLLM's ``GPUModelRunner.sample``'s rejection sampling, its drafted and
verified counts and ``postprocess_sampled``'s post_update) on the vocabulary split over the TP ranks."""

from aklr.plugins.vllm.models.deepseek_v41.greedy_verify.api import deepseek_v41_greedy_verify

__all__ = ["deepseek_v41_greedy_verify"]
