# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash's DSpark draft prep on vLLM 0.35.0 (ROCm): what runs between the target's sampling and the
draft's first layer, in fewer launches, every byte it writes vLLM's.

Inside the draft's FULL CUDA graph (``context_kv``): the draft's three layers take one MXFP8 quantization of the
projected target hidden states where vLLM quantizes the same bf16 rows once a layer; each layer's context K/V goes
into its cache through vLLM's insert with the query it discards left unfilled, where vLLM zero-fills it; and the
projection's norm writes the speculator's hidden-state rows itself, so vLLM's copy of them is a copy onto themselves,
which launches nothing. Before the replay (``inputs``, ``swa_meta``): the draft's inputs of its three KV cache groups
in one launch where vLLM launches once a group, and the token-to-request map with the three groups' sliding-window
metadata in one more where vLLM launches four.

Routes with no op behind them: they change which of vLLM's kernels run and how often, not what is written. The two
eager launches are vLLM's own Triton kernels with a dimension of groups (``kernels``); each is compared with vLLM's
launches at its first call of a shape, byte by byte, and vLLM's run where any byte differs (``checks``). No route's
choice reaches a collective, so none waits on the other ranks. ``AKLR_DISABLE`` with a module's ``ROUTE_ID`` turns
its routes off."""

from aklr.plugins.vllm.models.deepseek_v41.draft_prep import context_kv, inputs, speculators, swa_meta

__all__ = ["context_kv", "inputs", "speculators", "swa_meta"]
