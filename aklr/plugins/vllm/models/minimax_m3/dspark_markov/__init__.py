# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSpark draft's sequential Markov sampling (``DSparkSpeculator._sample_markov_chain``): its route (``api``)
and the op of one position past the bias GEMM (``minimax_m3_dspark_markov_step``)."""

from aklr.plugins.vllm.models.minimax_m3.dspark_markov import api
from aklr.plugins.vllm.models.minimax_m3.dspark_markov.api import minimax_m3_dspark_markov_step

__all__ = ["api", "minimax_m3_dspark_markov_step"]
