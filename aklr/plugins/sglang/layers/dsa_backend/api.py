# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import logging
import weakref

from torch.utils.weak import WeakTensorKeyDictionary

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.dsa_backend.contract import (
    DSA_DCP_DECODE_ABSORB_PREP,
    DSA_DCP_DECODE_PREP,
    DSA_DCP_GLOBAL_TOPK_ABSORB_PREP,
    DSA_KV_STORE_FP8,
    DSA_SPARSE_MLA_DECODE,
    DSA_SPARSE_MLA_PREFILL,
    DSA_TOPK_TRANSFORM,
)

__all__ = [
    "absorb_seen",
    "dcp_size",
    "dsa_dcp_decode_absorb_prep",
    "dsa_dcp_decode_prep",
    "dsa_dcp_global_topk_absorb_prep",
    "dsa_kv_store_fp8",
    "dsa_sparse_mla_decode",
    "dsa_sparse_mla_prefill",
    "dsa_topk_transform",
    "kv_store_done",
    "kv_store_operands",
    "kv_write",
    "leave_absorb",
    "offer_absorb",
]

# sglang's short-sequence path in triton_sparse_mla_fwd
_SGLANG_SHORT_TOPK = 512


@api(DSA_SPARSE_MLA_DECODE)
def dsa_sparse_mla_decode(q, kv_cache, topk_indices, sm_scale, native="triton"): ...


@api(DSA_SPARSE_MLA_PREFILL)
def dsa_sparse_mla_prefill(q, kv_cache, topk_indices, sm_scale, native="triton"): ...


@api(DSA_TOPK_TRANSFORM)
def dsa_topk_transform(score, lengths, page_table_size_1, cu_seqlens_q, out_page_indices): ...


# _forward_triton_decode, not forward_decode: sglang still picks the DSA decode
# implementation (triton, HIP's default), and this is the one the baseline measures.
@sglang_route(
    "sglang.srt.layers.attention.dsa_backend.DeepseekSparseAttnBackend._forward_triton_decode",
    versions=("0.5.23",),
)
def _forward_triton_decode(self, q_nope, q_rope, kv_cache, v_head_dim, page_table_1, sm_scale):
    """The decode's attention as one op call on the whole q, returned as sglang returns it,
    [tokens, heads, v_head_dim]; v_head_dim is q_nope's width, as sglang's kernel asserts."""
    q = _whole_query(q_nope, q_rope)
    # speculative decoding's draft steps are decodes too, a query per sequence over its own
    # top-k; a decode context parallel rank holds every dcp_size-th slot under global indices
    if q is None or dcp_size(self) > 1:
        return FallbackReason.OUT_OF_CONTRACT
    return dsa_sparse_mla_decode(
        q=q,
        kv_cache=kv_cache.view(-1, kv_cache.shape[-1]),
        topk_indices=page_table_1,
        sm_scale=sm_scale,
    )


# HIP's DSA top-k: sglang turns the v2 paged top-k off there for DSA models
@sglang_route("sgl_kernel.top_k.fast_topk_transform_fused", versions=("0.5.22", "0.5.23"))
def _fast_topk_transform_fused(score, lengths, page_table_size_1, cu_seqlens_q, topk, row_starts=None):
    """The DSA indexer's paged top-k as one op call, into the [rows, topk] int32 tensor
    sgl_kernel allocates; a ragged row_starts stays on sgl_kernel."""
    import torch

    if row_starts is not None:
        return FallbackReason.OUT_OF_CONTRACT
    return dsa_topk_transform(
        score=score,
        lengths=lengths,
        page_table_size_1=page_table_size_1,
        cu_seqlens_q=cu_seqlens_q,
        out_page_indices=score.new_empty((score.shape[0], topk), dtype=torch.int32),
    )


# HIP's DSA prefill, and with speculative decoding its target_verify and draft_extend_v2;
# forward_extend imports it at each call.
@sglang_route(
    "sglang.kernels.ops.attention.dsa.triton_sparse_mla.triton_sparse_mla_fwd",
    versions=("0.5.22", "0.5.23"),
)
def _triton_sparse_mla_fwd(
    q_nope, q_rope, kv, indices, sm_scale, d_v=512, topk_length=None, max_topk_length=None
):
    """New sequences' prefill as one op call; any other call as sparse_mla_verify's, a query per
    token over that token's own top-k."""
    import torch
    from sglang.srt.runtime_context import get_spec

    q = _whole_query(q_nope, q_rope)
    if q is None or d_v != q_nope.shape[-1] or topk_length is not None:
        return FallbackReason.OUT_OF_CONTRACT
    if (
        get_spec().speculative_algorithm is None
        and (max_topk_length is None or max_topk_length > _SGLANG_SHORT_TOPK)
        and not torch.cuda.is_current_stream_capturing()
        and _is_new_sequences(q.shape[0])
    ):
        output = dsa_sparse_mla_prefill(
            q=q,
            kv_cache=kv.view(-1, kv.shape[-1]),
            topk_indices=indices.squeeze(1),
            sm_scale=sm_scale,
        )
        if not isinstance(output, FallbackReason):
            return output.unsqueeze(0)
    from aklr.plugins.sglang.layers.sparse_mla.api import triton_sparse_mla_verify

    return triton_sparse_mla_verify(q, kv, indices, sm_scale, max_topk_length)


def dcp_size(backend):
    """The DSA backend's decode context parallel ranks: its dcp_size, or attn_dcp_size, as sglang
    0.5.23.dev20261120 names it; 1 for a backend with neither."""
    for name in ("dcp_size", "attn_dcp_size"):
        size = getattr(backend, name, None)
        if size is not None:
            return size
    return 1


def _is_new_sequences(tokens):
    """Whether this forward's sequences have no cached prefix (host lengths, no device sync)."""
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
    from sglang.srt.model_executor.forward_context import get_attn_backend, has_forward_context

    if not has_forward_context():
        return False
    backend = get_attn_backend()
    if not isinstance(backend, DeepseekSparseAttnBackend):
        return False
    metadata = backend.forward_metadata
    return metadata.seq_lens_sum == sum(metadata.dsa_extend_seq_lens_list) == tokens


def _whole_query(q_nope, q_rope):
    """The [tokens, heads, latent + rope] q whose two views forward_decode passes; None for two
    tensors apart."""
    tokens, heads, latent = q_nope.shape
    width = latent + q_rope.shape[-1]
    if not (
        q_rope.dtype == q_nope.dtype
        and q_rope.shape[:2] == q_nope.shape[:2]
        and q_nope.stride() == q_rope.stride() == (heads * width, width, 1)
        and q_rope.untyped_storage().data_ptr() == q_nope.untyped_storage().data_ptr()
        and q_rope.storage_offset() == q_nope.storage_offset() + latent
    ):
        return None
    return q_nope.as_strided((tokens, heads, width), q_nope.stride())


@api(DSA_DCP_DECODE_PREP)
def dsa_dcp_decode_prep(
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
): ...


@api(DSA_DCP_GLOBAL_TOPK_ABSORB_PREP)
def dsa_dcp_global_topk_absorb_prep(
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
): ...


@api(DSA_DCP_DECODE_ABSORB_PREP)
def dsa_dcp_decode_absorb_prep(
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
): ...


# The forward modes in which this process has seen the absorbed queries forward_absorb_rocm_prepare returned
# arrive at forward_triton_dcp_partial as they left: where the absorption can wait for the decode's prep.
_ABSORB_SEEN: set = set()
# The forward modes where a buffer left unfilled never reached that route: their prepares are sglang's whole.
_ABSORB_BARRED: set = set()
# a DCP replica's key rows, 512 first, per replica, with the replica's version when they were copied: the kernel
# reads 128 values a row
_KEY_ROWS = WeakTensorKeyDictionary()
_LOGGER = logging.getLogger(__name__)
_LOGGED: set[str] = set()


def _once(message: str, level=logging.WARNING) -> None:
    """Log each distinct message about where the queries' absorption is made, once per process."""
    if message not in _LOGGED:
        _LOGGED.add(message)
        _LOGGER.log(level, "aklr dsa_backend absorption: %s", message)


def absorb_seen(mode) -> bool:
    """Whether a DSA layer's prepare in forward mode ``mode`` may leave its queries' absorption to the decode:
    not where AKLR_DISABLE lists dsa_dcp_decode_absorb_prep@1.0."""
    return mode in _ABSORB_SEEN and DSA_DCP_DECODE_ABSORB_PREP.contract_id not in env.disabled_contracts()


def leave_absorb(layer, mode, absorbed, queries=None, replica=None) -> None:
    """Note on ``layer`` (the attention layer the backend is called with) what its prepare returned as the
    absorbed queries in forward mode ``mode``: sglang's own, for forward_triton_dcp_partial's route to learn
    that they reach it (``queries`` None), or an unfilled buffer with the queries [rows, heads, 128] and the
    replica w_kc_qrep whose torch.bmm would fill it, for that route's prep op to absorb them in its launch.
    An unfilled buffer an earlier prepare left that the route was never handed is not this call's: it gets its
    torch.bmm where something still holds it, and its forward mode's prepares are sglang's from then."""
    kept = getattr(layer, "_aklr_absorb", None)
    if kept is not None and kept[2] is not None:
        _bar(kept[0], "a buffer left unfilled was never handed to its decode; the next prepare dropped it")
        earlier = kept[1]()
        if earlier is not None:
            _absorb_late(earlier, *kept[2:])
    # the buffer by a weak reference: once sglang holds it no more, its call is over
    layer._aklr_absorb = (mode, weakref.ref(absorbed), queries, replica)


# A sparse layer's queries before absorption, offered by its prepare while its indexer runs: the global top-k's
# route then absorbs and quantizes them in its own launch (dsa_dcp_global_topk_absorb_prep) and leaves the
# attention's inputs on the layer for forward_triton_dcp_partial's route
_ABSORB_OFFER = None


def offer_absorb(layer, queries=None, q_rope=None, replica=None) -> None:
    """Offer (``queries`` given) or withdraw a layer's queries [rows, heads, 128], RoPE parts [rows, heads, 64]
    and replica w_kc_qrep to the global top-k's route."""
    global _ABSORB_OFFER
    _ABSORB_OFFER = None if queries is None else (layer, queries, q_rope, replica)


def _key_rows(replica):
    """The replica's rows turned 512 first: a copy made at the first call outside a CUDA graph capture, and
    again once the replica was written in place since (its version moved; an inference tensor has none, and
    its writes are not seen). None where the copy is missing or stale inside a capture."""
    import torch

    if replica.dtype != torch.bfloat16 or replica.dim() != 3 or not replica.is_contiguous():
        return None
    version = None if replica.is_inference() else replica._version
    kept = _KEY_ROWS.get(replica)
    if kept is not None and kept[0] == version:
        return kept[1]
    if torch.cuda.is_current_stream_capturing():
        return None
    rows = replica.transpose(1, 2).contiguous()
    _KEY_ROWS[replica] = (version, rows)
    return rows


def _absorb_owed(layer, q_nope, q_rope):
    """(queries, replica) where ``q_nope`` is the buffer its layer's prepare left unfilled, or a copy of it
    (another address, its shape, dtype and device, beside ``q_rope`` of the prepare's queries); else None. A
    buffer left that no longer exists is an earlier call's whose decode never ran: ``q_nope`` is sglang's own,
    and the buffer's forward mode is sglang's from then. Any other ``q_nope`` raises: no one computed it."""
    kept, layer._aklr_absorb = getattr(layer, "_aklr_absorb", None), None
    if kept is None:
        return None
    mode, buffer, queries, replica = kept
    absorbed = buffer()
    same = absorbed is not None and _at(absorbed) == _at(q_nope)
    if queries is None:
        if same and mode not in _ABSORB_BARRED:
            _ABSORB_SEEN.add(mode)
            _once(f"the prepares of {mode!r} leave the absorption to the decode", logging.INFO)
        return None
    if same:
        return queries, replica
    if absorbed is None:
        _bar(mode, "a buffer left unfilled was never handed to its decode; the next decode dropped it")
        return None
    # the RoPE parts are columns of the queries the prepare kept: this call's own record
    mine = q_rope.untyped_storage().data_ptr() == queries.untyped_storage().data_ptr()
    if mine and _like(q_nope) == _like(absorbed):
        _once(f"the decodes of {mode!r} are handed a copy of the buffer left unfilled, and absorb into it")
        return queries, replica
    found = (
        f"{_like(q_nope)} for its buffer of {_like(absorbed)}"
        if mine
        else "queries whose RoPE parts are not those of the queries it kept"
    )
    raise RuntimeError(
        f"forward_triton_dcp_partial was handed {found}, while the layer's prepare left that buffer unfilled in "
        f"{mode!r}: no one computed what it was handed. AKLR_DISABLE={DSA_DCP_DECODE_ABSORB_PREP.contract_id} "
        "keeps the absorption in sglang's forward_absorb_rocm_prepare."
    )


def _at(t):
    return t.data_ptr(), t.shape


def _like(t):
    return tuple(t.shape), t.dtype, t.device


def _bar(mode, why) -> None:
    """Keep forward mode ``mode``'s prepares sglang's whole from now on."""
    _ABSORB_SEEN.discard(mode)
    _ABSORB_BARRED.add(mode)
    _once(f"{why}; the prepares of {mode!r} are sglang's whole from now on")


def _absorb_late(absorbed, queries, replica) -> None:
    """forward_absorb_rocm_prepare's torch.bmm, into the buffer the layer's prepare returned."""
    import torch

    torch.bmm(queries.transpose(0, 1), replica, out=absorbed.transpose(0, 1))


def _absorb_prep(queries, replica, q_rope, **operands):
    """dsa_dcp_decode_absorb_prep on the replica's rows turned 512 first: a copy made at the op's first call
    with a replica, outside a CUDA graph capture."""
    import torch

    q_nope = _head_rows(queries, _NOPE_PITCH)
    if q_nope is None or replica.dtype != torch.bfloat16 or replica.dim() != 3 or not replica.is_contiguous():
        return FallbackReason.OUT_OF_CONTRACT
    rows = _key_rows(replica)
    if rows is None:
        return FallbackReason.NOT_WARMED
    return dsa_dcp_decode_absorb_prep(
        q_nope=q_nope,
        w_kc=rows,
        q_rope=q_rope,
        storage="row_major" if q_nope.is_contiguous() and q_rope.is_contiguous() else "strided_rows",
        **operands,
    )


# eager: where Dynamo compiles the caller, sglang's own code would read the buffer a prepare left unfilled
@sglang_route(
    "sglang.srt.layers.attention.dsa.dsa_backend_hip.forward_triton_dcp_partial",
    versions=("0.5.24.dev809",),
    eager=True,
)
def _forward_triton_dcp_partial(backend, q_nope, q_rope, kv_cache, page_table_1, layer):
    """forward_triton_dcp_partial on gfx950's sparse MLA decode kernel: the op prepares the attention's inputs
    (this rank's slots and the MXFP8 queries) in one call, then sglang's kernel and its split-K merge run as
    sparse_mla_decode_gfx950 runs them. Where the global top-k's route made those inputs in its launch from this
    call's slots, they are taken as they are. Where the layer's prepare left the queries' absorption
    (leave_absorb), the prep op that absorbs them in its launch is asked first; when it or this route declines,
    sglang's torch.bmm fills what the route was handed (the buffer, or a copy of it) before anything reads it.
    Handed other queries than that buffer's, the route raises."""
    import torch
    from sglang.kernels.ops.attention.dsa import sparse_mla_decode_gfx950 as decode
    from sglang.srt.layers.attention.dsa import dsa_backend_hip
    from sglang.srt.runtime_context import get_parallel

    prepped, layer._aklr_prepped = getattr(layer, "_aklr_prepped", None), None
    owed = _absorb_owed(layer, q_nope, q_rope)
    query_heads = None
    if (
        dsa_backend_hip._gfx950_decode_enabled()
        and decode.supports_sparse_mla_decode_gfx950(q_nope, kv_cache, layer.v_head_dim)
        and page_table_1.dim() == 2
        and page_table_1.dtype == torch.int32
        and page_table_1.shape[0] == q_nope.shape[0]
        and q_rope.shape[:2] == q_nope.shape[:2]
    ):
        query_heads = [_head_rows(q_nope, _NOPE_PITCH), _head_rows(q_rope, _ROPE_PITCH)]
    if query_heads is None or None in query_heads:
        if owed is not None:
            _absorb_late(q_nope, *owed)
        return FallbackReason.OUT_OF_CONTRACT
    rows, heads = q_nope.shape[:2]
    topk = page_table_1.shape[-1]
    world = backend.attn_dcp_size
    device = q_nope.device
    operands = dict(
        slots=page_table_1,
        q_rope=query_heads[1],
        local_slots=torch.empty((rows, topk), dtype=torch.int32, device=device),
        lengths=torch.empty((rows,), dtype=torch.int32, device=device),
        q_fp8=torch.empty((rows, heads, decode.D_V), dtype=torch.float8_e4m3fn, device=device),
        q_scale=torch.empty((rows, heads, decode.D_V // 32), dtype=torch.uint8, device=device),
        q_rope_out=torch.empty((rows, heads, decode.D_ROPE), dtype=torch.bfloat16, device=device),
        cp_world_size=world,
        rank=get_parallel().attn_dcp_rank,
    )
    out = FallbackReason.OUT_OF_CONTRACT
    # the global top-k's route made these inputs from this very top-k, the queries whose absorption this call
    # is owed and this call's RoPE parts
    if (
        prepped is not None
        and owed is not None
        and _same(prepped[0], page_table_1)
        and _same(prepped[6], owed[0])
        and _same(prepped[7], q_rope)
        and prepped[3].shape == operands["q_fp8"].shape
    ):
        out = prepped[1:6]
    elif owed is not None:
        out = _absorb_prep(*owed, **operands)
        if isinstance(out, FallbackReason):
            _absorb_late(q_nope, *owed)
    if isinstance(out, FallbackReason):
        out = dsa_dcp_decode_prep(
            q_nope=query_heads[0],
            storage="row_major" if all(t.is_contiguous() for t in query_heads) else "strided_rows",
            **operands,
        )
        if isinstance(out, FallbackReason):
            return out
    local_slots, lengths, q_fp8, q_scale, q_rope_out = out
    # as forward_triton_dcp_partial bounds the rows by their share and sparse_mla_decode_gfx950 splits them
    splits = decode.num_splits_for(rows, min(-(-topk // world), topk))
    o = torch.empty((rows, heads, decode.D_V), dtype=torch.bfloat16, device=device)
    lse = torch.empty((rows, heads), dtype=torch.float32, device=device)
    partial = rows * splits if splits > 1 else 1
    o_acc = torch.empty((partial, heads, decode.D_V), dtype=torch.float32, device=device)
    lse_acc = torch.empty((partial, heads), dtype=torch.float32, device=device)
    decode._jit_module().run(
        q_fp8,
        q_scale,
        q_rope_out,
        kv_cache.view(torch.uint8).reshape(-1, decode.ROW_BYTES),
        local_slots,
        lengths,
        o_acc,
        lse_acc,
        o,
        lse,
        float(layer.scaling),
        splits,
    )
    if splits > 1 and rows > 0:
        decode._merge_kernel[(rows * heads,)](o_acc, lse_acc, o, lse, heads, S=splits)
    return o, lse


@api(DSA_KV_STORE_FP8)
def dsa_kv_store_fp8(
    k_nope, k_rope, loc, kv_buffer, cp_world_size=8, storage="row_major", rank=0, no_values=None
): ...


@sglang_route(
    "sglang.srt.mem_cache.memory_pool.MLATokenToKVPool._write_mla_kv_buffer", versions=("0.5.24.dev809",)
)
def _write_mla_kv_buffer(self, dst_buffer, loc, cache_k_nope, cache_k_rope):
    """_write_mla_kv_buffer's fp8_ds_mla branch with power-of-two scales (Kimi-K3.1) as the op: the quantization
    and the scatter at this rank's rows in one call. The raw FP8 layout, the cast-on-store and the bf16 layouts,
    scales that are not powers of two, and any other shapes go to the writes declared with ``kv_write`` (the
    target has this one route), and stay with sglang where none takes them."""
    import torch
    from sglang.srt.runtime_context import get_parallel

    from aklr.plugins.sglang.layers.dsa_backend.reference import KV_ROW_BYTES, ROPE_DIM

    if not (
        self.dsa_kv_cache_store_fp8
        and self.kv_scale_ue8m0
        and isinstance(cache_k_rope, torch.Tensor)
        and cache_k_nope.dtype == cache_k_rope.dtype == torch.bfloat16
        and cache_k_nope.shape[-1] == 512
        and cache_k_rope.shape[-1] == ROPE_DIM
        and cache_k_nope.stride(-1) == cache_k_rope.stride(-1) == 1
        and loc.dim() == 1
        and loc.dtype == torch.int64
        and loc.is_contiguous()
        and dst_buffer.element_size() == 1
        and dst_buffer.is_contiguous()
        and dst_buffer.shape[-1] == KV_ROW_BYTES
    ):
        # a write being resolved is not made: sglang's own is left to its own call
        if _KV_RESOLVING is not None:
            return None
        return _other_kv_write(self, dst_buffer, loc, cache_k_nope, cache_k_rope)
    n_tokens = loc.shape[0]
    k_nope, k_rope = _token_rows(cache_k_nope, n_tokens, _NOPE_PITCH), _token_rows(cache_k_rope, n_tokens)
    if k_nope is None or k_rope is None:
        return None if _KV_RESOLVING is not None else FallbackReason.OUT_OF_CONTRACT
    # as _scatter_mla_rows picks its kernel's owner rule
    if self.write_loc_is_dcp_resolved or self.dcp_replicated:
        world, rank = 1, 0
    else:
        world, rank = get_parallel().attn_dcp_size, get_parallel().attn_dcp_rank
    operands = dict(
        k_nope=k_nope,
        k_rope=k_rope,
        loc=loc,
        kv_buffer=dst_buffer.view(torch.uint8).reshape(-1, KV_ROW_BYTES),
        cp_world_size=world,
        storage="row_major" if k_nope.is_contiguous() and k_rope.is_contiguous() else "strided_rows",
        rank=rank,
    )
    if _KV_RESOLVING is not None:
        _KV_RESOLVING.append((operands, self, dst_buffer, cache_k_nope))
        return None
    made, self._aklr_kv_stored = getattr(self, "_aklr_kv_stored", None), None
    if (
        made is not None
        and all(_same(made[name], operands[name]) for name in ("kv_buffer", "loc", "k_nope", "k_rope"))
        and all(made[name] == operands[name] for name in ("cp_world_size", "rank", "storage"))
    ):
        # this write went with an earlier launch (kv_store_done): the same buffer, slots, key parts and shards
        return None
    out = dsa_kv_store_fp8(**operands)
    # _write_mla_kv_buffer returns nothing
    return out if isinstance(out, FallbackReason) else None


# The pool's writes of other kinds than the route above takes, each called as the target is (kv_write).
_KV_WRITES: list = []


def kv_write(write):
    """Declare ``write``, called as MLATokenToKVPool._write_mla_kv_buffer is, for the KV writes the fp8_ds_mla
    route does not take. The target has that one route, which asks each declared write in turn, on the sglang
    builds the route is declared for, before it hands the call back to sglang: a write returns what a route
    does, and FallbackReason.OUT_OF_CONTRACT for a call it takes none of. A write being resolved
    (kv_store_operands) reaches none."""
    _KV_WRITES.append(write)
    return write


def _other_kv_write(pool, *write):
    """What the first declared write that takes this one returns (nothing, or the reason its op gives); else
    FallbackReason.OUT_OF_CONTRACT."""
    for other in _KV_WRITES:
        out = other(pool, *write)
        if out is not FallbackReason.OUT_OF_CONTRACT:
            return out
    return FallbackReason.OUT_OF_CONTRACT


# What the route above is resolving sglang's store_mla calls into instead of making them (kv_store_operands).
_KV_RESOLVING: list | None = None


def kv_store_operands(store):
    """dsa_kv_store_fp8's operands for the write ``store()`` makes (a call of sglang's store_mla on an fp8_ds_mla
    pool), with the pool, its buffer and the key that identify the write to kv_store_done; None when the write
    is not this route's. Nothing is stored: ``store`` runs with the route resolving instead of writing."""
    global _KV_RESOLVING
    _KV_RESOLVING = resolved = []
    try:
        store()
    finally:
        _KV_RESOLVING = None
    return resolved[0] if len(resolved) == 1 else None


def kv_store_done(write) -> None:
    """Note on its pool that ``write`` (kv_store_operands' result) was made by another launch: the route skips
    sglang's next call when it is that same write (its buffer, slots, key parts and shards)."""
    operands, pool, _, _ = write
    pool._aklr_kv_stored = operands


def _same(a, b) -> bool:
    """Whether a and b are one tensor's values: the same address, shape and strides."""
    return a.data_ptr() == b.data_ptr() and a.shape == b.shape and a.stride() == b.stride()


# How far apart, in values, the HIP kernels take the rows they read: a multiple of 8 for a NoPE part (they
# load it 16 bytes at a time) and, for the absorbing preps, of 4 for a RoPE part (8 bytes at a time). They
# raise on any other pitch, so a route leaves such rows to sglang.
_NOPE_PITCH, _ROPE_PITCH = 8, 4


def _token_rows(t, n_tokens, pitch=1):
    """t as [tokens, 1, width], a view whose rows are any distance apart: sglang passes [tokens, width] or
    [tokens, 1, width], columns of a wider projection; None for other shapes, and for rows that are not a
    multiple of ``pitch`` values apart."""
    if t.dim() == 3 and t.shape[:2] == (n_tokens, 1):
        t = t[:, 0]
    if t.dim() == 2 and t.shape[0] == n_tokens and t.stride(0) % pitch == 0:
        return t.unsqueeze(1)
    return None


def _head_rows(t, pitch):
    """q [rows, heads, width] as [rows * heads, 1, width], a view: head h of row r at r * heads + h, the heads
    evenly apart across rows (columns of dense [rows, heads, wider] heads); None when they are not, or are not
    a multiple of ``pitch`` values apart."""
    rows, heads, width = t.shape
    if t.stride(2) != 1 or t.stride(1) % pitch or (rows > 1 and t.stride(0) != heads * t.stride(1)):
        return None
    return t.as_strided((rows * heads, 1, width), (t.stride(1), width, 1), t.storage_offset())


# The DSA indexer's global top-k under decode context parallelism on ROCm (dsa_dcp_sharded_hip.dcp_global_topk
# calls it after the scores' all-gather, a decode or target verify step's every sparse layer)
@sglang_route(
    "sglang.kernels.ops.attention.dsa.dcp_topk_hip.dcp_global_slots_hip", versions=("0.5.24.dev809",)
)
def _dcp_global_slots_hip(gathered, positions, global_lens, page_table, out, span, world, rank):
    """dcp_global_slots_hip where its layer's prepare offered the queries (offer_absorb): the top-k into sglang's
    out, which the route returns, and the attention's inputs in the same launch
    (dsa_dcp_global_topk_absorb_prep), left on the layer for forward_triton_dcp_partial's route. Any other call,
    and one the op declines, is sglang's kernel."""
    import torch

    global _ABSORB_OFFER
    offer, _ABSORB_OFFER = _ABSORB_OFFER, None
    rows = out.shape[0]
    if (
        offer is None
        or world != 8
        or rows == 0
        or global_lens.shape[0] < rows
        or page_table.shape[0] < rows
        or not out.is_contiguous()
        or not page_table[:rows].is_contiguous()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    layer, queries, q_rope, replica = offer
    if queries.dim() != 3 or queries.shape[0] != rows or q_rope.shape[:2] != queries.shape[:2]:
        return FallbackReason.OUT_OF_CONTRACT
    query_heads = [_head_rows(queries, _NOPE_PITCH), _head_rows(q_rope, _ROPE_PITCH)]
    w_kc = _key_rows(replica)
    if None in query_heads or w_kc is None:
        return FallbackReason.OUT_OF_CONTRACT
    heads, device = queries.shape[1], out.device
    prepped = (
        out,
        torch.empty((rows, 2048), dtype=torch.int32, device=device),
        torch.empty((rows,), dtype=torch.int32, device=device),
        torch.empty((rows, heads, 512), dtype=torch.float8_e4m3fn, device=device),
        torch.empty((rows, heads, 16), dtype=torch.uint8, device=device),
        torch.empty((rows, heads, 64), dtype=torch.bfloat16, device=device),
    )
    done = dsa_dcp_global_topk_absorb_prep(
        gathered=gathered,
        positions=positions,
        global_lens=global_lens[:rows],
        page_table=page_table[:rows],
        q_nope=query_heads[0],
        w_kc=w_kc,
        q_rope=query_heads[1],
        span=span,
        rank=rank,
        storage="row_major" if all(t.is_contiguous() for t in query_heads) else "strided_rows",
        out=out,
        local_slots=prepped[1],
        lengths=prepped[2],
        q_fp8=prepped[3],
        q_scale=prepped[4],
        q_rope_out=prepped[5],
    )
    if isinstance(done, FallbackReason):
        return done
    # with the queries they were made of, for forward_triton_dcp_partial's route to know its own
    layer._aklr_prepped = (*prepped, queries, q_rope)
    return out
