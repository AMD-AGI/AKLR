# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import itertools
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import torch

from aklr.core.operator import Baseline, Performance
from aklr.plugins.sglang.models.glm53.dsa.attend.reference import SCALING
from aklr.plugins.sglang.models.glm53.dsa.layout import BLOCK, PAGE

LAYERS = 78  # each has a KV cache of its own


class Glm53DsaAttendBaseline(Baseline):
    """What sglang runs on gfx950 from the queries on, with its triton sparse attention and an FP8 KV cache:
    triton_sparse_mla_fwd as its DSA backend's forward_extend calls it, w_vc by aiter's batched GEMM
    (rocm_absorb_v_bmm), and o_proj as its FP8 linears run on aiter.
    """

    def __init__(self) -> None:
        super().__init__()
        self._longest = 0  # list of the last call outside a graph: a server knows it on the host

    def run(
        self,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        w_vc: torch.Tensor,
        w_scale: torch.Tensor,
        o_proj_weight: torch.Tensor,
        o_proj_weight_scale_inv: torch.Tensor,
    ) -> torch.Tensor:
        # on use: AKLR also loads without sglang
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla import triton_sparse_mla_fwd
        from sglang.srt.layers.quantization.fp8_utils import aiter_w8a8_block_fp8_linear
        from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm import (
            rocm_absorb_v_bmm,
        )

        if not torch.cuda.is_current_stream_capturing():
            self._longest = int((topk_indices >= 0).sum(1).max())
        heads, latent, _ = w_vc.shape
        attended = triton_sparse_mla_fwd(
            q_nope=query[..., :latent],
            q_rope=query[..., latent:],
            kv=kv_cache,
            indices=topk_indices.unsqueeze(1),
            sm_scale=SCALING,
            d_v=latent,
            topk_length=None,
            max_topk_length=self._longest,
        )
        layer = SimpleNamespace(
            w_kc=w_vc,  # only its dtype is read, which w_vc has too
            w_vc=w_vc,
            w_scale=w_scale,
            num_local_heads=heads,
            o_proj=SimpleNamespace(weight=o_proj_weight, weight_scale_inv=o_proj_weight_scale_inv),
        )
        values = rocm_absorb_v_bmm(layer, attended.view(-1, heads, latent))
        return aiter_w8a8_block_fp8_linear(values, o_proj_weight, [BLOCK, BLOCK], o_proj_weight_scale_inv)

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As Baseline's, with copies of all inputs but the KV cache, which is too large to copy: each call
        reads it from another page on. So none finds its KV entries in the GPU's cache, as in a server.
        """
        own = dict(inputs)
        cache = own.pop("kv_cache")
        spare = len(cache) // PAGE - int(inputs["topk_indices"].max()) // PAGE - 1
        caches = itertools.cycle([cache[spare * turn // LAYERS * PAGE :] for turn in range(LAYERS)])
        return super().profile(lambda **copy: fn(**copy, kv_cache=next(caches)), own)
