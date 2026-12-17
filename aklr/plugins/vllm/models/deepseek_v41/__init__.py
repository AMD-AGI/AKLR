# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash on ROCm (vLLM's ``models/deepseek_v41/amd``): with ``--monokernel``, a decode step's layer that
does not index, the target's and the DSpark draft's, as one launch a rank (``mono_layer``), an index consumer's
(``index_layer``), a ratio-2 KV source's (``compress_index_layer``) and the candidate source's (``candidate_layer``),
and both Engram layers' projections at the step's prologue (``engram_kv``); with or without it, the verify tail of a
greedy DSpark step on the vocabulary split over the TP ranks (``greedy_verify``), the target's and the DSpark draft's
prep before their first layers in fewer launches (``step_prep``), the draft's head (``hc_head``), its base logits from
an FP8 copy of the LM head (``draft_head``) and its Markov steps on that split (``draft_markov_split``); a target step
of 12 to 48 rows with its residual stream token parallel over the TP ranks (``tokpar``); and a prefill step's layer
with its two all-reduces beside its own work (``prefill_overlap``)."""

from aklr.plugins.vllm.models.deepseek_v41 import (
    candidate_layer,
    compress_index_layer,
    draft_head,
    draft_markov_split,
    engram_kv,
    greedy_verify,
    hc_head,
    index_layer,
    mono_layer,
    prefill_overlap,
    step_prep,
    tokpar,
)

__all__ = [
    "candidate_layer",
    "compress_index_layer",
    "draft_head",
    "draft_markov_split",
    "engram_kv",
    "greedy_verify",
    "hc_head",
    "index_layer",
    "mono_layer",
    "prefill_overlap",
    "step_prep",
    "tokpar",
]
