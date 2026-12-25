# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 0.5.22 and 0.5.23 run on HIP for a speculative step's DSA sparse MLA: native
"tilelang", DeepseekSparseAttnBackend._forward_tilelang's tilelang_sparse_fwd; native "triton",
forward_extend's triton_sparse_mla_fwd. And, for DeepSeek-V4's sparse decode, sglang 0.5.23's
hip_flash_mla.aiter_sparse_decode_fwd."""

from __future__ import annotations

from aklr.core.contract.baseline import OpBaseline
from aklr.plugins.sglang.layers.dsa_backend.reference import ROPE_DIM

__all__ = ["Dsv4SparseDecodeBaseline", "SparseMlaVerifyBaseline"]


class SparseMlaVerifyBaseline(OpBaseline):
    def baseline(
        self, *, q, kv_cache, topk_indices, sm_scale, native="tilelang", rope_dim=ROPE_DIM, output=None
    ):
        """The native kernel as the backend calls it, the pool as [rows, 1, kv_dim] and the top-k
        as [tokens, 1, topk]; tilelang's top-k padded with -1 to 64 entries a block, as
        _forward_tilelang pads it (GLM-5.3-Flash's 2051 entries to 2112), and its d_v the row's
        width when rows have no RoPE part."""
        import torch

        latent = q.shape[-1] - rope_dim
        kv = kv_cache.view(kv_cache.shape[0], 1, -1)
        if native == "tilelang":
            from sglang.kernels.ops.attention.dsa.tilelang_kernel import tilelang_sparse_fwd

            padding = (-topk_indices.shape[-1]) % 64
            if padding:
                topk_indices = torch.nn.functional.pad(topk_indices, (0, padding), value=-1)
            attended = tilelang_sparse_fwd(
                q=q, kv=kv, indices=topk_indices.unsqueeze(1), sm_scale=sm_scale, d_v=latent
            )
        else:
            from sglang.kernels.ops.attention.dsa.triton_sparse_mla import triton_sparse_mla_fwd

            # forward_extend's max_topk_length: the table's width once a context fills it
            attended = triton_sparse_mla_fwd(
                q_nope=q[..., :latent],
                q_rope=q[..., latent:],
                kv=kv,
                indices=topk_indices.unsqueeze(1),
                sm_scale=sm_scale,
                d_v=latent,
                topk_length=None,
                max_topk_length=topk_indices.shape[-1],
            )
        # [1, tokens, heads, latent], as the backend returns it
        return {"output": attended.squeeze(0)}


class Dsv4SparseDecodeBaseline(OpBaseline):
    """What sglang 0.5.23 runs for DeepSeek-V4's sparse decode on gfx950 (SGLANG_HACK_FLASHMLA_BACKEND auto):
    hip_flash_mla.aiter_sparse_decode_fwd, aiter's gluon pa_decode_sparse with skip_reduce and sglang's own
    split combine (the inverse RoPE folded into it), or one split and a standalone inverse RoPE."""

    def baseline(
        self,
        *,
        q,
        kv_cache,
        indices,
        extra_kv_cache,
        extra_indices,
        attn_sink,
        sm_scale,
        freqs=None,
        positions=None,
        output=None,
        kv_cache_layout="row_major",
    ):
        """The call as DeepseekV4HipRadixBackend makes it: q as [tokens, 1, heads, 512], each index list as
        [tokens, 1, width], inv_rope = (freqs, positions) when the model passes it. kv_cache_layout only names
        how the pools are stored; they go to sglang's call as they are."""
        from sglang.srt.layers.attention.hip_flash_mla import aiter_sparse_decode_fwd

        n_tokens, n_heads, dim = q.shape
        out, _ = aiter_sparse_decode_fwd(
            q.view(n_tokens, 1, n_heads, dim),
            kv_cache,
            indices.view(n_tokens, 1, -1),
            attn_sink,
            sm_scale,
            extra_k_cache=extra_kv_cache,
            extra_indices_in_kvcache=extra_indices.view(n_tokens, 1, -1),
            inv_rope=None if freqs is None else (freqs, positions),
        )
        return {"output": out.view(n_tokens, n_heads, dim)}
