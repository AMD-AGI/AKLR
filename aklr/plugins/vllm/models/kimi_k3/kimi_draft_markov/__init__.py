# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Markov rounds of Kimi-K3's and K3.1's DSpark drafts on a vocabulary split over the TP ranks: the two ops,
and the route on vLLM's loading of the draft that makes them its ``sample_sequential``."""

from aklr.plugins.vllm.models.kimi_k3.kimi_draft_markov.api import (
    kimi_k3_draft_markov_finish,
    kimi_k3_draft_markov_round,
)

__all__ = ["kimi_k3_draft_markov_finish", "kimi_k3_draft_markov_round"]
