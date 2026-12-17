# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash's step prep on vLLM 0.35.0 (ROCm), the target's and the DSpark draft's: what runs before
each model's first layer, in fewer launches, every byte it writes vLLM's.

The target's, before its FULL replay: the three uploads of the batch's arrays in one launch that reads them from host
memory (``uploads``), where vLLM copies each from pinned memory; the logits' rows, positions, sequence lengths, input
ids and logits' indices in one launch (``target_inputs``) where vLLM launches three kernels; the token-to-request map
with the four SWA groups' sliding-window metadata in one launch (``swa_meta``) where vLLM launches five; and each
compressed slot mapping in one launch (``compressed_slots``) where vLLM fills its buffer and then launches.

Both models' token embeddings, inside their FULL CUDA graphs (``embedding``): one launch from the whole table each
rank keeps where vLLM gathers from the rank's shard of the vocabulary and all-reduces the ranks' rows, four launches.

The target's outputs. Inside its FULL CUDA graph (``head_rows``): the final norm and the mono layers' DSpark captures
write vLLM's persistent rows of the capture themselves, so the capture's four copies into them are copies onto
themselves, which launch nothing.

The DSpark draft's, between the target's sampling and its first layer. Inside the draft's FULL CUDA graph
(``context_kv``): the draft's three layers take one MXFP8 quantization of the projected target hidden states where
vLLM quantizes the same bf16 rows once a layer; each layer's context K/V goes into its cache through vLLM's insert with
the query it discards left unfilled, where vLLM zero-fills it, and the three layers' K/V are one GEMM of their K/V
rows and one launch of their norms, rotations, quantizations and inserts, where vLLM launches four kernels a layer;
the projection's norm writes the speculator's hidden-state rows itself, so vLLM's copy of them is a copy onto
themselves, which launches nothing. Before the replay
(``inputs``, ``swa_meta``): the draft's inputs of its three KV cache groups in one launch where vLLM launches once a
group, and the token-to-request map with the three groups' sliding-window metadata in one more where vLLM launches
four.

A decode batch of more than 32 rows (``swa_decode_meta``'s ``MAX_ROWS``), the target's or the draft's, takes the
rest of vLLM's SWA metadata build, eight launches a group; ``swa_meta`` makes those one launch too, up to 512 rows.

Routes with no op behind them: they change which of vLLM's kernels run and how often, not what is written. The eager
launches are vLLM's own Triton kernels, with a dimension of groups or as parts of one kernel (``kernels``); each is
compared with vLLM's calls at its first call of a shape, byte by byte, and vLLM's run where any byte differs
(``checks``). No route's choice reaches a collective, so none waits on the other ranks, but the embedding's, which
takes vLLM's all-reduce away: the ranks decide it together, once (``embedding``). ``AKLR_DISABLE`` with a module's
``ROUTE_ID`` turns its routes off."""

from aklr.plugins.vllm.models.deepseek_v41.step_prep import (
    compressed_slots,
    context_kv,
    embedding,
    head_rows,
    inputs,
    speculators,
    swa_meta,
    target_inputs,
    uploads,
)

__all__ = [
    "compressed_slots",
    "context_kv",
    "embedding",
    "head_rows",
    "inputs",
    "speculators",
    "swa_meta",
    "target_inputs",
    "uploads",
]
