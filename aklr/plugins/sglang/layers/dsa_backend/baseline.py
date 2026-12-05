# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 0.5.23 runs on HIP by default: for DeepseekSparseAttnBackend._forward_triton_decode,
its triton split-K sparse MLA decode; for forward_extend's sparse MLA prefill, triton_sparse_mla_fwd;
for the DSA indexer's decode top-k, sgl_kernel's."""

import torch
from torch.utils.weak import WeakTensorKeyDictionary

from aklr.core.contract.baseline import OpBaseline
from aklr.plugins.sglang.layers.dsa_backend.reference import ROPE_DIM

__all__ = [
    "DsaDcpDecodeAbsorbPrepBaseline",
    "DsaDcpDecodePrepBaseline",
    "DsaDcpGlobalTopkAbsorbPrepBaseline",
    "DsaKvStoreFp8Baseline",
    "DsaSparseMlaDecodeBaseline",
    "DsaSparseMlaPrefillBaseline",
    "DsaTopkTransformBaseline",
]


def _tilelang(q, kv_cache, topk_indices, sm_scale):
    """Native "tilelang": tilelang_sparse_fwd as DeepseekSparseAttnBackend._forward_tilelang calls it."""
    from aklr.plugins.sglang.layers.sparse_mla.baseline import SparseMlaVerifyBaseline

    return SparseMlaVerifyBaseline().baseline(
        q=q, kv_cache=kv_cache, topk_indices=topk_indices, sm_scale=sm_scale, native="tilelang"
    )


class DsaSparseMlaDecodeBaseline(OpBaseline):
    def baseline(self, *, q, kv_cache, topk_indices, sm_scale, native="triton", output=None):
        """Native "tilelang": _tilelang. Native "triton": triton_sparse_mla_decode_splitk as _forward_triton_decode calls it: q as its latent
        and RoPE views, the pool as [rows, 1, kv_dim], the top-k as [tokens, 1, topk]; its
        split-K workspace grows per stream and is kept (the backend's is too)."""
        if native == "tilelang":
            return _tilelang(q, kv_cache, topk_indices, sm_scale)
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode import (
            triton_sparse_mla_decode_splitk,
        )

        latent = q.shape[-1] - ROPE_DIM
        attended = triton_sparse_mla_decode_splitk(
            q_nope=q[..., :latent],
            q_rope=q[..., latent:],
            kv=kv_cache.view(kv_cache.shape[0], 1, -1),
            indices=topk_indices.unsqueeze(1),
            sm_scale=sm_scale,
            d_v=latent,
        )
        # [1, tokens, heads, latent], as the backend returns it
        return {"output": attended.squeeze(0)}


class DsaSparseMlaPrefillBaseline(OpBaseline):
    def baseline(self, *, q, kv_cache, topk_indices, sm_scale, native="triton", output=None):
        """Native "tilelang": _tilelang. Native "triton": triton_sparse_mla_fwd as forward_extend calls it
        (sparse prefill: max_topk_length > 512)."""
        if native == "tilelang":
            return _tilelang(q, kv_cache, topk_indices, sm_scale)
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla import triton_sparse_mla_fwd

        latent = q.shape[-1] - ROPE_DIM
        attended = triton_sparse_mla_fwd(
            q_nope=q[..., :latent],
            q_rope=q[..., latent:],
            kv=kv_cache.view(kv_cache.shape[0], 1, -1),
            indices=topk_indices.unsqueeze(1),
            sm_scale=sm_scale,
            d_v=latent,
        )
        # [1, tokens, heads, latent], as the backend returns it
        return {"output": attended.squeeze(0)}


class DsaTopkTransformBaseline(OpBaseline):
    def baseline(self, *, score, lengths, page_table_size_1, cu_seqlens_q, out_page_indices):
        """sgl_kernel's fast_topk_transform_fused, into the caller's out_page_indices."""
        import sgl_kernel  # noqa: F401, registers torch.ops.sgl_kernel

        torch.ops.sgl_kernel.fast_topk_transform_fused(
            score, lengths, out_page_indices, page_table_size_1, cu_seqlens_q, None
        )
        return {"out_page_indices": out_page_indices}


class DsaDcpDecodePrepBaseline(OpBaseline):
    def baseline(
        self,
        *,
        slots,
        q_nope,
        q_rope,
        q_fp8,
        q_scale,
        q_rope_out,
        cp_world_size=8,
        storage="row_major",
        rank=0,
        local_slots=None,
        lengths=None,
    ):
        """What sglang 0.5.24's forward_triton_dcp_partial runs before its attention kernel on gfx950:
        dcp_localize_compact's kernel on the slots, then sparse_mla_decode_gfx950's MXFP8 quantization of
        q, here writing the caller's outputs."""
        import triton
        from sglang.kernels.ops.attention.dsa.sparse_mla_decode_gfx950 import _mxfp8_quant_kernel
        from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import _localize_compact_kernel

        rows = slots.shape[0]
        heads = q_nope.shape[0] // rows
        device = q_nope.device
        # as dcp_localize_compact allocates its own
        if local_slots is None:
            local_slots = torch.empty_like(slots)
        if lengths is None:
            lengths = torch.empty(rows, dtype=torch.int32, device=device)
        _localize_compact_kernel[(rows,)](
            slots,
            slots.stride(0),
            local_slots,
            local_slots.stride(0),
            lengths,
            cp_world_size,
            rank,
            TOPK=slots.shape[-1],
        )
        _mxfp8_quant_kernel[(rows, triton.cdiv(heads, 16))](
            q_nope,
            q_fp8,
            q_scale,
            q_rope,
            q_rope_out,
            # head h of row r is the tensors' row r * heads + h
            heads * q_nope.stride(0),
            q_nope.stride(0),
            heads * q_rope.stride(0),
            q_rope.stride(0),
            heads,
            HB=16,
        )
        return {
            "local_slots": local_slots,
            "lengths": lengths,
            "q_fp8": q_fp8,
            "q_scale": q_scale,
            "q_rope_out": q_rope_out,
        }


# w_kc's rows as sglang holds a DCP replica of them: (heads, 128, 512) contiguous, made once per weight
_KEY_REPLICAS = WeakTensorKeyDictionary()


class DsaDcpDecodeAbsorbPrepBaseline(DsaDcpDecodePrepBaseline):
    def baseline(
        self,
        *,
        slots,
        q_nope,
        w_kc,
        q_rope,
        cp_world_size=8,
        storage="row_major",
        rank=0,
        local_slots=None,
        lengths=None,
        q_fp8=None,
        q_scale=None,
        q_rope_out=None,
    ):
        """What sglang 0.5.24 runs for a replicated-query DSA layer between q_b's GEMM and the attention
        kernel: forward_absorb_rocm_prepare's torch.bmm of the queries' (heads, rows, 128) view and the
        replica w_kc_qrep, a contiguous (heads, 128, 512) tensor, into the transposed view of a (rows,
        heads, 512) buffer, then DsaDcpDecodePrepBaseline's two launches on that buffer. The contract's
        w_kc is the replica's rows, 512 first: the replica is made from them once per weight, outside the
        timed calls after the first."""
        replica = _KEY_REPLICAS.get(w_kc)
        if replica is None:
            replica = _KEY_REPLICAS[w_kc] = w_kc.transpose(1, 2).contiguous()
        heads = w_kc.shape[0]
        rows = q_nope.shape[0] // heads
        queries = q_nope.as_strided(
            (rows, heads, q_nope.shape[-1]), (heads * q_nope.stride(0), q_nope.stride(0), 1)
        )
        absorbed = q_nope.new_empty((rows, heads, w_kc.shape[1]))
        torch.bmm(queries.transpose(0, 1), replica, out=absorbed.transpose(0, 1))
        # as sparse_mla_decode_gfx950 allocates its own
        if q_fp8 is None:
            q_fp8 = torch.empty(absorbed.shape, dtype=torch.float8_e4m3fn, device=absorbed.device)
        if q_scale is None:
            q_scale = torch.empty(
                (rows, heads, absorbed.shape[-1] // 32), dtype=torch.uint8, device=absorbed.device
            )
        if q_rope_out is None:
            q_rope_out = q_rope.new_empty((rows, heads, q_rope.shape[-1]))
        return super().baseline(
            slots=slots,
            q_nope=absorbed.view(rows * heads, 1, -1),
            q_rope=q_rope,
            q_fp8=q_fp8,
            q_scale=q_scale,
            q_rope_out=q_rope_out,
            cp_world_size=cp_world_size,
            storage=storage,
            rank=rank,
            local_slots=local_slots,
            lengths=lengths,
        )


class DsaKvStoreFp8Baseline(OpBaseline):
    def baseline(
        self, *, k_nope, k_rope, loc, kv_buffer, cp_world_size=8, storage="row_major", rank=0, no_values=None
    ):
        """What sglang 0.5.24's MLATokenToKVPool._write_mla_kv_buffer runs for Kimi-K3.1's fp8_ds_mla rows under
        DCP: quantize_k_cache_separate with power-of-two scales, then the DCP-sharded scatter that skips slot 0
        (set_mla_kv_buffer_dcp_sharded_triton's kernel, the rank given here instead of read from sglang)."""
        from sglang.kernels.ops.kvcache.mla_buffer import _set_mla_kv_buffer_impl
        from sglang.kernels.ops.quantization.dsa_quant_k_cache import quantize_k_cache_separate

        nope_part, rope_part = quantize_k_cache_separate(k_nope, k_rope, scale_ue8m0=True)
        _set_mla_kv_buffer_impl(
            kv_buffer,
            loc,
            nope_part,
            rope_part,
            reserved_skip_index=0,
            dcp_world_size=cp_world_size,
            dcp_rank=rank,
        )
        return {
            "no_values": torch.empty(0, dtype=torch.float32, device=kv_buffer.device)
            if no_values is None
            else no_values
        }


class DsaDcpGlobalTopkAbsorbPrepBaseline(OpBaseline):
    def baseline(
        self,
        *,
        gathered,
        positions,
        global_lens,
        page_table,
        q_nope,
        w_kc,
        q_rope,
        span=512,
        rank=0,
        storage="row_major",
        out=None,
        local_slots=None,
        lengths=None,
        q_fp8=None,
        q_scale=None,
        q_rope_out=None,
    ):
        """sglang 0.5.24's dcp_global_slots_hip (a 1024-thread block a row), then DsaDcpDecodeAbsorbPrepBaseline's
        three launches on its out."""
        from sglang.kernels.ops.attention.dsa.dcp_topk_hip import dcp_global_slots_hip

        if out is None:
            out = torch.empty(positions.shape, dtype=torch.int32, device=positions.device)
        world = gathered.shape[0] // positions.shape[0]
        dcp_global_slots_hip(
            gathered, positions, global_lens, page_table, out, span=span, world=world, rank=rank
        )
        prep = DsaDcpDecodeAbsorbPrepBaseline().baseline(
            slots=out,
            q_nope=q_nope,
            w_kc=w_kc,
            q_rope=q_rope,
            cp_world_size=world,
            storage=storage,
            rank=rank,
            local_slots=local_slots,
            lengths=lengths,
            q_fp8=q_fp8,
            q_scale=q_scale,
            q_rope_out=q_rope_out,
        )
        return {"out": out, **prep}
