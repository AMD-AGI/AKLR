# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSpark draft Markov sampling chain with the vocabulary split over the TP group
(``akr_sampling.markov_sequential``), in one kernel a rank that exchanges each step's maximum over peer memory."""

from aklr.plugins.vllm.models.kimi_k3.markov_gumbel_tp.api import kimi_k3_markov_gumbel_tp

__all__ = ["kimi_k3_markov_gumbel_tp"]
