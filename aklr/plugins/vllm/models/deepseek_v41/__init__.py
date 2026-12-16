# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash on ROCm (vLLM's ``models/deepseek_v41/amd``): with ``--monokernel``, a decode step's layer that
does not index, the target's and the DSpark draft's, as one launch a rank (``mono_layer``), an index consumer's
(``index_layer``), a ratio-2 KV source's (``compress_index_layer``) and the candidate source's (``candidate_layer``);
with or without it, the verify tail of a greedy DSpark step on the vocabulary split over the TP ranks
(``greedy_verify``), the DSpark draft's prep before its first layer in fewer launches (``draft_prep``), its head
(``hc_head``) and its Markov steps on that split (``draft_markov_split``)."""

from aklr.plugins.vllm.models.deepseek_v41 import (
    candidate_layer,
    compress_index_layer,
    draft_markov_split,
    draft_prep,
    greedy_verify,
    hc_head,
    index_layer,
    mono_layer,
)

__all__ = [
    "candidate_layer",
    "compress_index_layer",
    "draft_markov_split",
    "draft_prep",
    "greedy_verify",
    "hc_head",
    "index_layer",
    "mono_layer",
]
