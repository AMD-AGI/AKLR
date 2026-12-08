# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A served verify step's attention metadata: five chains of small torch / Triton ops as one HIP launch each,
writing every tensor as SGLang does (integers: bitwise, checked at the first eager call of each):

- the compressed-attention metadata (``_init_compressed_attn_metadata_triton``; ``gfx950/compressed_metadata.cuh``),
- the fp4 index-K write slots (``prepare_fp4_k_write_metadata``; ``fp4_kwrite_meta.cuh``),
- the unified-KV decode streams (``build_decode_streams``; ``decode_streams.cuh``),
- the unified-KV per-token prefill map (``_attach_unified_kv_prefill_meta``; ``prefill_meta.cuh``),
- the SWA page indices (``get_swa_page_indices``; ``swa_indices.cuh``).

They run while the backend builds a step's metadata (``init_forward_metadata*``), outside the model's forward, and
act only on a step the monokernel serves."""

from __future__ import annotations

import contextvars

import torch

from aklr.plugins.sglang.monokernels.deepseek_v4_pro.glue import agreed, differs, load, refused, route, served

SGLANG_READS = {
    "srt/layers/attention/deepseek_v4_backend_hip_radix.py": (
        # the functions below are reached through these names
        "prepare_fp4_k_write_metadata,\n            )\n\n            metadata.fp4_k_write_metadata = prepare_fp4_k_write_metadata(",
        ") = runtime.build_decode_streams(",
        "swa_page_indices = self.get_swa_page_indices(",
        # the prefill map's padding: what the kernel writes past num_tokens
        "value=self.token_to_kv_pool.unified_swa_window,",
        "state_slot = torch.cat(\n                (state_slot, req_pool_indices_repeated[num_tokens:padded_num_tokens])",
        # the SWA indices' window
        "offsets = pos_causal.unsqueeze(1) - torch.arange(\n            SWA_WINDOW,",
    ),
    "kernels/ops/attention/dsv4/metadata_kernel.py": ("return _init_compressed_attn_metadata_triton(",),
}

# whether the step whose metadata the backend builds is one the monokernel serves
_SERVED: contextvars.ContextVar[bool] = contextvars.ContextVar("aklr_v4pro_metadata_served", default=False)


def _serve(name: str, sglang, ours, compared=lambda out: out):
    """``ours()`` where the step is served and the verdict ``name`` agrees (``compared`` of ``sglang()`` against
    that of ``ours()``: what SGLang's function writes), else ``sglang()``. Both return what SGLang's returns."""
    if not _SERVED.get() or refused(name):
        return sglang()
    if not agreed(name, lambda: differs(compared(sglang()), compared(ours()), name)):
        return sglang()
    return ours()


def _i32(*shape, device):
    return torch.empty(*shape, dtype=torch.int32, device=device)


def _compressed(
    orig, seq_lens, positions, raw_out_loc, page_table=None, page_size=0, compute_page_indices=True
):
    def ours():
        bs, writes, dev = seq_lens.shape[0], raw_out_loc.shape[0], seq_lens.device
        c4 = (raw_out_loc.new_empty(writes, dtype=torch.int64), *(_i32(bs, device=dev) for _ in range(3)))
        c128 = (raw_out_loc.new_empty(writes, dtype=torch.int64), *(_i32(bs, device=dev) for _ in range(3)))
        c128_page_size = page_size // 128 if compute_page_indices else 1
        pages = _i32(bs, c128_page_size * page_table.shape[1], device=dev) if compute_page_indices else None
        table = page_table if page_table is not None else _i32(0, device=dev)
        load("compressed_metadata.cuh", "CompressedMetadataKernel::run").run(
            seq_lens,
            positions,
            raw_out_loc,
            table,
            *c4,
            *c128,
            pages if pages is not None else _i32(0, device=dev),
            int(c128_page_size),
        )
        return (*c4, *c128, pages)

    return _serve(
        "metadata_compressed",
        lambda: orig(seq_lens, positions, raw_out_loc, page_table, page_size, compute_page_indices),
        ours,
    )


def _kwrite(orig, plan, out_loc, rope_table_len):
    def ours():
        from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import FP4KWriteMetadata

        words = plan[1].view(torch.int32)
        positions, slots = (words.new_empty(words.shape[0], dtype=torch.int64) for _ in range(2))
        load("fp4_kwrite_meta.cuh", "Fp4KWriteMetaKernel::run").run(
            words, out_loc.to(torch.int64).contiguous(), positions, slots, int(plan.compress_ratio), int(rope_table_len),
            bool(plan.is_decode),
        )  # fmt: skip
        return FP4KWriteMetadata(positions, slots)

    return _serve("metadata_kwrite", lambda: orig(plan, out_loc, rope_table_len), ours)


def _streams(orig, **kw):
    def ours():
        n, dev = kw["state_slot"].shape[0], kw["state_slot"].device
        win, hca_width, csa_width = kw["win"], kw["hca_page_indices"].shape[1], kw["csa_width"]
        indptr = [_i32(n + 1, device=dev) for _ in range(3)]
        streams = (
            _i32(n * win, device=dev),
            _i32(n * (win + hca_width), device=dev),
            _i32(n * (win + csa_width), device=dev),
        )
        lens = (kw["swa_len"][:n], kw["hca_len"][:n], kw["csa_len"][:n])
        load("decode_streams.cuh", "DecodeStreamsKernel::run").run(
            kw["state_slot"], kw["positions"][:n], *lens, kw["hca_page_indices"][:n], *indptr, *streams, int(win),
            int(kw["ring_stride"]), int(kw["swa_pages"]),
        )  # fmt: skip
        return streams[0], indptr[0], streams[1], indptr[1], streams[2], indptr[2]

    def compared(out):
        """the indptrs and the streams' written parts (they are torch.empty): the SWA prefix of each, and the HCA
        stream's compressed tail (the CSA one's is the top-k's or the attention's to fill)"""
        n = kw["state_slot"].shape[0]
        swa, hca = kw["swa_len"][:n].long(), kw["hca_len"][:n].long()
        parts = []
        for stream, indptr, length in (
            (out[0], out[1], swa),
            (out[2], out[3], swa + hca),
            (out[4], out[5], swa),
        ):
            starts = indptr[:n].long().repeat_interleave(length)
            offsets = torch.arange(starts.numel(), device=starts.device) - (
                length.cumsum(0) - length
            ).repeat_interleave(length)
            parts += [indptr, stream[starts + offsets]]
        return tuple(parts)

    return _serve("metadata_streams", lambda: orig(**kw), ours, compared)


_PF = ("pf_state_slot", "pf_chunk_start", "pf_cu_q", "pf_final_pos")


def _prefill(
    orig, backend, core, rows, rows_repeated, seq_lens, extend_lens, num_tokens, exact_num_tokens=True
):
    padded = core.positions_casual.shape[0]
    args = (core, rows, rows_repeated, seq_lens, extend_lens, num_tokens, exact_num_tokens)
    if (
        not _SERVED.get()
        or not exact_num_tokens
        or (num_tokens < padded and rows_repeated.dtype != rows.dtype)
    ):
        return orig(backend, *args)

    def sglang():
        orig(backend, *args)
        return tuple(getattr(core.unified, k) for k in _PF)

    def ours():
        out = (rows.new_empty(padded), *(rows.new_empty(padded, dtype=torch.int64) for _ in range(3)))
        load("prefill_meta.cuh", "PrefillMetaKernel::run").run(
            rows, rows_repeated if num_tokens < padded else rows, seq_lens, extend_lens, *out, int(num_tokens),
            int(backend.token_to_kv_pool.unified_swa_window),
        )  # fmt: skip
        return out

    out = _serve("metadata_prefill", sglang, ours)
    if core.unified is None:
        from sglang.srt.layers.attention.deepseek_v4_backend_hip_radix import UnifiedKvMetadata

        core.unified = UnifiedKvMetadata()
    for k, t in zip(_PF, out):
        setattr(core.unified, k, t)


def _swa(orig, backend, seq_lens_casual, req_pool_indices_repeated):
    def ours():
        seq, rows = seq_lens_casual.flatten(), req_pool_indices_repeated.flatten()
        t, dev = seq.shape[0], seq.device
        out = (_i32(t, device=dev), _i32(t, device=dev), _i32(t, 128, device=dev), _i32(t, device=dev))
        mapping = backend.token_to_kv_pool.full_to_swa_index_mapping.detach()
        load("swa_indices.cuh", "SwaIndicesKernel::run").run(seq, rows, backend.req_to_token, mapping, *out)
        return out[2]

    return _serve("metadata_swa", lambda: orig(backend, seq_lens_casual, req_pool_indices_repeated), ours)


def _step(orig, backend, forward_batch, *args, **kwargs):
    token = _SERVED.set(served(forward_batch))
    try:
        return orig(backend, forward_batch, *args, **kwargs)
    finally:
        _SERVED.reset(token)


def install() -> None:
    from sglang.kernels.ops.attention.dsv4 import fp4_indexer_hip, metadata_kernel
    from sglang.kernels.ops.attention.dsv4.unified_kv_kernels import runtime
    from sglang.srt.layers.attention.deepseek_v4_backend_hip_radix import DeepseekV4HipRadixBackend as Backend

    for name in (
        "init_forward_metadata_in_graph",
        "init_forward_metadata_out_graph",
        "init_forward_metadata",
    ):
        route(Backend, name, _step)
    route(metadata_kernel, "_init_compressed_attn_metadata_triton", _compressed)
    route(fp4_indexer_hip, "prepare_fp4_k_write_metadata", _kwrite)
    route(runtime, "build_decode_streams", _streams)
    route(Backend, "_attach_unified_kv_prefill_meta", _prefill)
    route(Backend, "get_swa_page_indices", _swa)
