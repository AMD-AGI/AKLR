# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A verify step's C4 and C128 compression as one launch per compressor: compress, compressor-state write and the
compressed rows' store (the latent's RMSNorm, RoPE and fp8 two-pool store; the C4 indexer's fp4 index-K write),
reading the wkv_gate GEMM's bf16 output, where SGLang casts it to fp32 and launches the three separately. Same device
code as SGLang's (``gfx950/compress_c4.cuh``, ``compress_c128.cuh``): bitwise, checked at the first eager call of
each compressor kind. The write shares the launch only where no write of the call can alias a state row a
compression of it reads (``_fuse_ok``); other calls keep SGLang's code."""

from __future__ import annotations

import torch

from aklr.plugins.sglang.monokernels.deepseek_v4_pro.glue import (
    agreed,
    load,
    refused,
    route,
    routed,
    step_batch,
)

SGLANG_READS = {
    # the cast this piece drops: everything downstream of the GEMM is the compress call
    "srt/layers/attention/dsv4/compressor.py": ("return tgemm.mm(x, weight, otype=x.dtype).float()",),
    # the call this piece takes over, by keyword, after forward_unified picked the caches
    "srt/layers/attention/dsv4/compressor_v2.py": (
        "self._forward_compress_all_in_one(\n            kv_score_buffer=",
        "assert kv_score_buffer.shape[-1] == last_dim\n            kv_score_buffer = kv_score_buffer.view(-1, compress_ratio, last_dim)",
        'norm_weight = getattr(norm, "fp4_weight_bf16", norm_weight)',
        'attr_name = f"c{compress_ratio}_compress_metadata"',
    ),
    # the block aiter_k_indexer_fp4_cache_write passes
    "kernels/ops/attention/dsv4/fp4_indexer_hip.py": ("_KV_BLOCK_SIZE = 64",),
    # the verdict's one-request plan: SGLang's call reads these off the step's metadata
    "srt/layers/attention/deepseek_v4_backend_hip_radix.py": (
        "metadata.fp4_k_write_metadata = prepare_fp4_k_write_metadata(\n                metadata.c4_compress_metadata,\n"
        "                metadata.core_attn_metadata.c4_out_loc,\n                self.MAX_SEQ_LEN_FOR_CAPTURE,",
    ),
    # the plans' layout the one-request cut reads
    "kernels/jit/include/sgl_kernel/deepseek_v4/compress_v2.cuh": (
        "  uint32_t seq_len;\n  uint16_t ragged_id;\n  uint16_t buffer_len;",
        "struct alignas(8) WritePlan {\n  /// \\brief Stage 0 (CPU): packed `(batch_id << 16) | ragged_id`.\n"
        "  /// \\brief Stage 1 (GPU): just `ragged_id`.\n  uint32_t ragged_id;",
    ),
}

_COUNTERS: dict = {}
# takes a call instead of launching it (post_gemm.py's, the call's launch joins its layer's)
DEFER: list = []


def store_counters(device: torch.device, n: int) -> torch.Tensor:
    """The C128 store's per-plan arrival counters: zero between launches (the last block resets its plan's), one
    buffer a device so a CUDA graph bakes its address."""
    buf = _COUNTERS.get(device)
    if buf is None or buf.numel() < n:
        buf = _COUNTERS[device] = torch.zeros(max(n, 1 << 16), dtype=torch.int32, device=device)
    return buf


def kind(c: dict) -> str:
    return f"compress_c{c['ratio']}_{c['head_dim']}"


def launch(c: dict) -> None:
    """One compressor's launch from its call ``c`` (``_call``): the state, the store and ``c["out"]``."""
    from sglang.kernels.jit.utils import is_arch_support_pdl, make_cpp_args

    buf, src, out, ape, plan, ratio = (
        c[k] for k in ("kv_score_buffer", "kv_score_input", "out", "ape", "plan", "ratio")
    )
    # the kernel reads the bf16 kv_score into the fp32 math of SGLang's fp32 input
    args = make_cpp_args(
        c["head_dim"], buf.dtype, torch.float32, out.dtype, is_arch_support_pdl(), torch.bfloat16
    )
    entry = "run_prefill_fused_store" if c["head_dim"] == 512 else "run_prefill_fused_idxstore"
    module = load(f"compress_c{ratio}.cuh", f"FlashCompress{ratio}Kernel<{args}>::{entry}", *args)
    extra = (store_counters(out.device, plan[1].shape[0]),) if ratio == 128 else ()
    module.run(buf, src, out, ape, *plan[1:3], *c["store"], *extra, ratio)


def _fuse_ok(backend, num_tokens: int, ratio: int) -> bool:
    """A verify call's compress and state write may share a launch when no write can alias a state row a
    compression of the same call reads: within a request a write is at most extend_len + window - 2 positions
    after such a row, and aliases at a multiple of the ring size."""
    forward_batch = step_batch()
    bs = forward_batch.batch_size
    if not forward_batch.forward_mode.is_target_verify() or bs <= 0 or num_tokens % bs:
        return False
    window = ratio * (2 if ratio == 4 else 1)
    return num_tokens // bs + window - 2 < backend.token_to_kv_pool.get_ring_size(compress_ratio=ratio)


def _call(backend, kw: dict) -> dict | None:
    """The launch's arguments for a ``_forward_compress_all_in_one`` call, or None where it does not apply."""
    from sglang.srt.layers.attention.dsv4.compressor_v2 import _use_online_compress

    ratio, head_dim, src, norm = kw["compress_ratio"], kw["head_dim"], kw["kv_score_input"], kw["norm"]
    if (
        _use_online_compress(ratio)
        or src.dtype != torch.bfloat16
        or not _fuse_ok(backend, src.shape[0], ratio)
    ):
        return None
    plan = backend._get_paged_compress_metadata(ratio)
    if plan.is_decode:
        return None
    loc = kw["out_loc"].to(torch.int64)
    if head_dim == 512:
        if kw["kv_cache_rope"] is None or kw["use_fp4_indexer"] or kw["bf16_store"] or kw["page_size"] != 1:
            return None
        freqs = torch.view_as_real(kw["freqs_cis_cache"]).flatten(-2)
        store = (
            norm.weight,
            float(norm.variance_epsilon),
            freqs,
            loc,
            kw["kv_cache"].view(-1, 512),
            kw["kv_cache_rope"].view(-1, 128),
        )
        out_dtype = torch.float32
    else:
        from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import _KV_BLOCK_SIZE

        if not kw["use_fp4_indexer"] or kw["rope_cache"] is None:
            return None
        cos, sin = kw["rope_cache"]
        payload, scales = (
            kw["kv_cache"].view(torch.uint8).view(-1),
            kw["kv_scale_cache"].view(torch.uint8).view(-1),
        )
        store = (
            norm.fp4_weight_bf16,
            float(norm.variance_epsilon),
            cos,
            sin,
            loc,
            payload,
            scales,
            _KV_BLOCK_SIZE,
        )
        out_dtype = torch.bfloat16
    return {
        "kv_score_buffer": kw["kv_score_buffer"].view(-1, ratio, 2 * head_dim * (2 if ratio == 4 else 1)),
        "kv_score_input": src,
        "out": src.new_empty((plan[1].shape[0], head_dim), dtype=out_dtype),
        "ape": kw["ape"].view(-1, head_dim),
        "plan": plan,
        "ratio": ratio,
        "head_dim": head_dim,
        "store": store,
    }


def _sglang(orig, backend, kw: dict):
    """SGLang's own call, on the fp32 kv_score it computes (the routed GEMM handed out bf16)."""
    return orig(backend, **{**kw, "kv_score_input": kw["kv_score_input"].float()})


def written(c: dict) -> list[torch.Tensor]:
    """What a call writes, read back: the state, and the latent's stored rows or the whole index-K cache."""
    store = c["store"]
    if c["head_dim"] == 512:
        loc = store[3].clamp(min=0)
        return [c["kv_score_buffer"].clone(), store[4][loc], store[5][loc]]
    return [c["kv_score_buffer"].clone(), store[5].clone(), store[6].clone()]


def one_request(c: dict) -> dict:
    """``c`` cut to the step's first request, storing to rows of its own. A capture's warm-up batch puts every
    request on one state slot and every token on one cache row, where one request's writes alias another's reads
    and compressions overwrite each other's rows (a real batch's cannot): the checks run on one request whose
    tokens store to distinct rows."""
    from sglang.kernels.ops.attention.dsv4.compress import CompressorPrefillPlan

    src = c["kv_score_input"]
    rows = src.shape[0] // step_batch().batch_size
    plan_c, plan_w = c["plan"][1], c["plan"][2]
    # CompressPlan's second word holds its ragged id in the low 16 bits, WritePlan's first word is its ragged id
    plan_c = plan_c[(plan_c.view(torch.int32)[:, 1] & 0xFFFF) < rows].contiguous()
    plan_w = plan_w[plan_w.view(torch.int32)[:, 0] < rows].contiguous()
    store = list(c["store"])
    tokens = torch.arange(src.shape[0], dtype=torch.int64, device=src.device)
    if c["head_dim"] == 512:
        # the pool's last rows: the SWA ring of the warm-up's requests is at its first ones
        store[3] = store[4].shape[0] - src.shape[0] + tokens
    else:
        store[4] = tokens
    return {
        **c,
        "plan": CompressorPrefillPlan(c["ratio"], plan_c, plan_w),
        "out": c["out"].new_empty((plan_c.shape[0], c["head_dim"])),
        "store": tuple(store),
    }


def fill_state(c: dict) -> None:
    """A capture's warm-up reads compressor state no request wrote: filled with defined values for the checks, so
    that both sides compress numbers (the warm-up's outputs are discarded)."""
    c["kv_score_buffer"].normal_(generator=torch.Generator(c["kv_score_buffer"].device).manual_seed(0))


def _why(orig, backend, kw: dict, c: dict) -> str | None:
    """Whether the launch writes what SGLang's three kernels write, from the same state, for one request."""
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import prepare_fp4_k_write_metadata

    c = one_request(c)
    kw = {**kw, "out_loc": c["store"][3 if c["head_dim"] == 512 else 4].to(kw["out_loc"].dtype)}
    meta, name = backend.forward_metadata, f"c{c['ratio']}_compress_metadata"
    saved = {name: getattr(meta, name), "fp4_k_write_metadata": getattr(meta, "fp4_k_write_metadata", None)}
    setattr(meta, name, c["plan"])
    if c["head_dim"] == 128:
        meta.fp4_k_write_metadata = prepare_fp4_k_write_metadata(
            c["plan"], kw["out_loc"], backend.MAX_SEQ_LEN_FOR_CAPTURE
        )
    fill_state(c)
    state = c["kv_score_buffer"].clone()
    runs = []
    try:
        for _ in range(2):
            c["kv_score_buffer"].copy_(state)
            _sglang(orig, backend, kw)
            runs.append(written(c))
    finally:
        for k, v in saved.items():
            setattr(meta, k, v)
    for _ in range(2):
        c["kv_score_buffer"].copy_(state)
        launch(c)
        runs.append(written(c))
    same = [all(torch.equal(a, b) for a, b in zip(runs[i], runs[i + 1])) for i in (0, 2)]
    want = runs[0]
    bad = [f"repeatable: SGLang {same[0]}, ours {same[1]}"]
    for name, w, g in zip(("state", "latent store", "rope store"), want, written(c)):
        if not torch.equal(w, g):
            rows = (w != g).reshape(w.shape[0], -1).any(1)
            bad.append(
                f"{name} ({int((w != g).sum())} of {w.numel()} elements, {int(rows.sum())} of {rows.numel()} rows)"
            )
    return f"{'; '.join(bad)} differ from SGLang's" if len(bad) > 1 else None


def _all_in_one(orig, backend, **kw):
    if not routed():
        return orig(backend, **kw)
    c = _call(backend, kw)
    if c is None or not agreed(kind(c), lambda: _why(orig, backend, kw, c)):
        return (
            _sglang(orig, backend, kw)
            if kw["kv_score_input"].dtype == torch.bfloat16
            else orig(backend, **kw)
        )
    if not any(take(c) for take in DEFER):
        launch(c)
    return None


def _wkv_gate(orig, compressor, x):
    """The GEMM's bf16 output as it is (SGLang casts it to fp32 for its compress kernel)."""
    from sglang.srt.layers.attention.dsv4 import compressor as owner
    from sglang.srt.layers.attention.dsv4.compressor_v2 import _use_online_compress

    weight = getattr(compressor.wkv_gate, "weight", None)
    if not routed() or not owner._use_aiter or weight is None or weight.dtype != torch.bfloat16:
        return orig(compressor, x)
    if _use_online_compress(compressor.ratio) or refused(
        f"compress_c{compressor.ratio}_{compressor.head_dim}"
    ):
        return orig(compressor, x)
    cat = compressor.__dict__.get("_aklr_c4cat")
    out = cat.get(compressor, x) if cat is not None else None
    return out if out is not None else owner.tgemm.mm(x, weight, otype=x.dtype)


def install() -> None:
    from sglang.srt.layers.attention.dsv4.compressor import Compressor
    from sglang.srt.layers.attention.dsv4.compressor_v2 import CompressorBackendMixin

    route(CompressorBackendMixin, "_forward_compress_all_in_one", _all_in_one)
    route(Compressor, "_compute_wkv_gate", _wkv_gate)
