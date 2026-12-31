# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import contextvars
import logging
import os
import sys

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.models.deepseek_v41.contract import (
    DEEPSEEK_V41_DRAFT_BLOCK_METADATA,
    DEEPSEEK_V41_DRAFT_COMMIT,
    DEEPSEEK_V41_DRAFT_HEAD,
    DEEPSEEK_V41_DRAFT_INJECT,
    DEEPSEEK_V41_HC_BOUNDARY,
    DEEPSEEK_V41_HC_BOUNDARY_POST,
    DEEPSEEK_V41_HC_SINKHORN,
    DEEPSEEK_V41_VERIFY_METADATA,
    DEEPSEEK_V41_WO_A_MXFP8,
)

__all__ = [
    "DRAFT_HEAD_LOGGED",
    "MIN_FUSED_NORM_ROWS",
    "SGLANG_ACCEPT_TAIL_KNOB",
    "SGLANG_KNOBS",
    "SGLANG_PRESHUFFLE_KNOB",
    "Built",
    "deepseek_v41_draft_block_metadata",
    "deepseek_v41_draft_commit",
    "deepseek_v41_draft_head",
    "deepseek_v41_draft_inject",
    "deepseek_v41_hc_boundary",
    "deepseek_v41_hc_boundary_post",
    "deepseek_v41_hc_sinkhorn",
    "deepseek_v41_verify_metadata",
    "deepseek_v41_wo_a_mxfp8",
    "enable_draft_head",
    "is_dsv41_flash",
    "register_verify_start",
    "serves_flash",
    "slice_width",
    "take_draft_head",
]

_LOGGER = logging.getLogger(__name__)
_VERSIONS = ("0.5.23", "1.0.0")


@api(DEEPSEEK_V41_HC_BOUNDARY)
def deepseek_v41_hc_boundary(residual, pre_prev, hc_fn, y=None, part_mix=None, part_sq=None): ...


@api(DEEPSEEK_V41_HC_BOUNDARY_POST)
def deepseek_v41_hc_boundary_post(
    x, residual, post, comb, pre_prev, hc_fn, residual_out=None, y=None, part_mix=None, part_sq=None
): ...


@api(DEEPSEEK_V41_HC_SINKHORN)
def deepseek_v41_hc_sinkhorn(
    part_mix,
    part_sq,
    hc_scale,
    hc_base,
    rms_eps,
    hc_eps,
    k,
    sinkhorn_iters=20,
    pre=None,
    post=None,
    comb=None,
): ...


@api(DEEPSEEK_V41_WO_A_MXFP8)
def deepseek_v41_wo_a_mxfp8(o, wo_a, quantized=None, scales=None, *, storage="row_major"): ...


@api(DEEPSEEK_V41_VERIFY_METADATA)
def deepseek_v41_verify_metadata(
    seq_lens,
    req_pool_indices,
    out_cache_loc,
    req_to_token,
    full_to_swa,
    sparse_indices,
    page_table,
    page_table_c1,
    page_table_c2,
    c128_page_indices,
    rows_per_request=6,
    row_values=None,
    row_slots=None,
    swa_page_indices=None,
): ...


@api(DEEPSEEK_V41_DRAFT_BLOCK_METADATA)
def deepseek_v41_draft_block_metadata(
    seq_lens,
    req_pool_indices,
    out_cache_loc,
    req_to_token,
    full_to_swa,
    page_table,
    rows_per_request=5,
    row_values=None,
    swa_page_indices=None,
): ...


@api(DEEPSEEK_V41_DRAFT_HEAD)
def deepseek_v41_draft_head(
    seq_lens,
    req_pool_indices,
    out_cache_loc,
    req_to_token,
    full_to_swa,
    input_ids,
    embedding,
    row_values,
    page_table,
    rows_per_request=5,
    swa_page_indices=None,
    streams=None,
): ...


@api(DEEPSEEK_V41_DRAFT_INJECT)
def deepseek_v41_draft_inject(
    kv_0,
    kv_1,
    kv_2,
    kv_norm_weight_0,
    kv_norm_weight_1,
    kv_norm_weight_2,
    freqs,
    positions,
    cache_loc,
    full_to_swa,
    commit_lens,
    swa_cache_0,
    swa_cache_1,
    swa_cache_2,
    rows_per_request=6,
    layout="row_major",
    eps=1e-6,
    swa_slots=None,
): ...


@api(DEEPSEEK_V41_DRAFT_COMMIT)
def deepseek_v41_draft_commit(
    hidden,
    main_proj,
    main_proj_scale,
    main_norm_weight,
    wkv,
    wkv_scale,
    kv_norm_weight_0,
    kv_norm_weight_1,
    kv_norm_weight_2,
    freqs,
    positions,
    cache_loc,
    full_to_swa,
    commit_lens,
    swa_cache_0,
    swa_cache_1,
    swa_cache_2,
    rows_per_request=6,
    tp_size=4,
    layout="row_major",
    eps=1e-6,
    main_eps=1e-20,
    swa_slots=None,
): ...


# --- model init -----------------------------------------------------------------------------------------------

# Building DeepSeek-V4.1-Flash (DeepseekV4ForCausalLM.__init__) marks the process: the DSpark step's routes
# below serve only the model they were written and checked on, and leave every other DeepSeek-V4 config to SGLang.
# It also turns on SGLang's own knobs for it, which SGLang keeps off by default; a value the server sets stays.

# its DSpark host-path folds, which SGLang reads at every call (``envs.X.get()``), first in the DSpark worker it
# builds after the target model
SGLANG_KNOBS = (
    "SGLANG_OPT_DSV41_DSPARK_POST_FOLD",
    "SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE",
    "SGLANG_OPT_DSV41_DSPARK_MID_FOLD",
    "SGLANG_OPT_DSV41_DSPARK_ONE_LAUNCH_COMMIT_STAGE",
    "SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH",
    "SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS",
)
# its static verify graph's greedy accept tail in one launch, which SGLang leaves out where its accept-graph TP
# sync site is on; read when the DSpark worker builds its verify epilogue, after the target model
SGLANG_ACCEPT_TAIL_KNOB = "SGLANG_DSPARK_FUSED_ACCEPT_TAIL"
# the dense layers' fp8 weights in aiter's (16, 16) shuffle for aiter's preshuffled MXFP8 GEMM; read when the
# weights are processed after loading, so after the model is built
SGLANG_PRESHUFFLE_KNOB = "SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE"
# DeepSeek-V4.1-Flash's config.json: the keys that tell it from DeepSeek-V4's other configs
_FLASH = {
    "hidden_size": 5120,
    "n_routed_experts": 384,
    "num_experts_per_tok": 6,
    "hc_mult": 4,
    "q_lora_rank": 1280,
    "index_topk": 512,
}


class Built:
    """What this process built: DeepSeek-V4.1-Flash (``flash``), set once its model init returns."""

    flash = False


def is_dsv41_flash(config) -> bool:
    """Whether a DeepSeek-V4 config is DeepSeek-V4.1-Flash's."""
    return all(getattr(config, key, None) == value for key, value in _FLASH.items())


def serves_flash() -> bool:
    """Whether this process built DeepSeek-V4.1-Flash, so its DSpark step's routes serve."""
    return Built.flash


@sglang_route("sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM.__init__", versions=_VERSIONS, around=True)
def _model_init(orig, self, config, quant_config=None, prefix=""):
    """SGLang's model init; then, for DeepSeek-V4.1-Flash, the process marked and SGLang's knobs for it set."""
    orig(self, config, quant_config=quant_config, prefix=prefix)
    if not is_dsv41_flash(config):
        return
    Built.flash = True
    for knob in (*SGLANG_KNOBS, SGLANG_ACCEPT_TAIL_KNOB, SGLANG_PRESHUFFLE_KNOB):
        os.environ.setdefault(knob, "1")


# --- mHC boundary ---------------------------------------------------------------------------------------------

# Columns of every copy one program owns, by row count. sglang slices 64 and reads the count back
# from part_sq.shape[0], so the slicing is AKLR's to choose -- but the norm launch that follows
# reduces every slice, so what has to be minimised is the pair, not the boundary. Measured on MI355X
# (work_tp4/pair_{nopost,post}.log, the pair against sglang's own pair):
#
#   rows            6      12      48     192     384
#   32 columns   1.14x   1.14x   1.04x   0.96x   1.02x
#   64 columns   1.08x   1.09x   1.09x   1.12x   1.04x
#   128 columns  0.89x   0.89x   0.90x   1.01x   1.15x
#
# (with a pending post; without one the same widths win, at 1.07x / 1.07x / 1.00x.) Tuning the
# boundary alone picks 16 columns everywhere and loses the step: it is 1.3-1.6x on its own and up to
# 0.89x on the pair.
#
# 128 columns is not used although the table shows it ahead at 384 rows: that is the one row count
# it was measured at, and a concurrency-32 verify batch runs from 6 to 384 rows. With a tier for it,
# the online point lost 0.4% of throughput while its ITL kept the 2.4% the decode gained; on its own
# the boundary is 0.92-1.00x at 448-512 rows. 64 columns is ahead at every row count measured.
_SLICE_WIDTHS = ((24, 32), (1 << 30, 64))


def slice_width(n_rows: int) -> int:
    """The hidden columns one program owns at this row count."""
    return next(width for limit, width in _SLICE_WIDTHS if n_rows <= limit)


@sglang_route("sglang.kernels.ops.layernorm.mhc_boundary_hip._hc_boundary_partials", versions=_VERSIONS)
def _hc_boundary_partials(
    x, residual, post_in, comb_in, pre_prev, hc_fn, residual_out, y, *, hc_mult, prefill=None
):
    """DeepSeek-V4's mHC boundary, with the previous pre's collapse, as one op call into sglang's residual_out and
    y; the partials are sliced by ``slice_width``, which the norm launch that reduces them reads back from their
    shape. The boundary without a collapse, and the prefill regime a caller forces, stay on sglang.

    From 1024 rows sglang runs a gfx950 prefill kernel instead of its Triton one; the op takes those rows too where
    its schemas measured ahead of that kernel (the baseline is sglang's own regime choice)."""
    import torch
    from sglang.srt.runtime_context import get_exec

    m, _, h = residual.shape
    has_post = x is not None
    if (
        prefill
        # slice_width turns on the row count, and the norm that reduces the partials reads their
        # shape: the same request in another batch would reduce over another grouping
        or get_exec().deterministic.enable_deterministic_inference
        or pre_prev is None
        or y is None
        or m == 0
        or h % slice_width(m)
        or not residual.is_contiguous()
        or (has_post and not x.is_contiguous())
    ):
        return FallbackReason.OUT_OF_CONTRACT
    slices, mix = h // slice_width(m), hc_fn.shape[0]
    part_mix = torch.empty((slices, m, mix), dtype=torch.float32, device=residual.device)
    part_sq = torch.empty((slices, m), dtype=torch.float32, device=residual.device)
    if has_post:
        out = deepseek_v41_hc_boundary_post(
            x, residual, post_in, comb_in, pre_prev, hc_fn, residual_out, y, part_mix, part_sq
        )
    else:
        out = deepseek_v41_hc_boundary(residual, pre_prev, hc_fn, y, part_mix, part_sq)
    if isinstance(out, FallbackReason):
        return out
    return out[-2], out[-1]


# --- mHC coefficients -----------------------------------------------------------------------------------------

# From this many rows the coefficients go to the op ahead of the norm launch, which then runs the norm alone
# (MI355X, 16384 rows: 136 us against sglang's fused 202 us); below it sglang's one launch hides the reduce
MIN_FUSED_NORM_ROWS = 4096


def _coefficients(
    part_mix, part_sq, hc_scale, hc_base, pre, post, comb, *, k, rms_eps, hc_mult, sinkhorn_iters, hc_eps
):
    """The op into sglang's pre / post / comb, or why it does not run."""
    from sglang.srt.runtime_context import get_exec

    if (
        # the op sums the slices in an order of its own, the same at every batch size, but not sglang's
        get_exec().deterministic.enable_deterministic_inference
        or hc_mult != 4
        or not (part_mix.is_contiguous() and part_sq.is_contiguous())
        or not (pre.is_contiguous() and post.is_contiguous() and comb.is_contiguous())
    ):
        return FallbackReason.OUT_OF_CONTRACT
    out = deepseek_v41_hc_sinkhorn(
        part_mix,
        part_sq,
        hc_scale.float().contiguous(),
        hc_base.float().contiguous(),
        rms_eps,
        hc_eps,
        k,
        sinkhorn_iters,
        pre=pre,
        post=post,
        comb=comb,
    )
    return out if isinstance(out, FallbackReason) else None


@sglang_route("sglang.kernels.ops.layernorm.mhc_boundary_hip.hc_mix_reduce_sinkhorn_vec", versions=_VERSIONS)
def _hc_mix_reduce_sinkhorn_vec(
    part_mix,
    part_sq,
    hc_scale,
    hc_base,
    pre,
    post,
    comb,
    *,
    k,
    rms_eps,
    mix,
    hc_mult,
    num_slices,
    sinkhorn_iters,
    hc_eps,
):
    """The coefficients' reduce + sinkhorn launched alone (``HcCoefficients.materialize``)."""
    return _coefficients(
        part_mix,
        part_sq,
        hc_scale,
        hc_base,
        pre,
        post,
        comb,
        k=k,
        rms_eps=rms_eps,
        hc_mult=hc_mult,
        sinkhorn_iters=sinkhorn_iters,
        hc_eps=hc_eps,
    )


@sglang_route(
    "sglang.kernels.ops.layernorm.mhc_boundary_hip.rmsnorm_with_sinkhorn",
    versions=_VERSIONS,
    around=True,
)
def _rmsnorm_with_sinkhorn(orig, x, weight, eps, coefficients, *, emit_fp8=False, fake_quant=True):
    """From ``MIN_FUSED_NORM_ROWS`` rows, the pending coefficients through the op first; sglang's launch then finds
    them materialized and runs the norm alone. Below it, or where the op does not run, sglang's fused launch."""
    c = coefficients
    if not c.materialized and c.num_rows >= MIN_FUSED_NORM_ROWS:
        reason = _coefficients(
            c.part_mix,
            c.part_sq,
            c.hc_scale,
            c.hc_base,
            c._pre,
            c._post,
            c._comb,
            k=c.k,
            rms_eps=c.rms_eps,
            hc_mult=c.hc_mult,
            sinkhorn_iters=c.sinkhorn_iters,
            hc_eps=c.hc_eps,
        )
        if reason is None:
            c.materialized = True
    return orig(x, weight, eps, coefficients, emit_fp8=emit_fp8, fake_quant=fake_quant)


# --- wo_a -----------------------------------------------------------------------------------------------------


def _row_stride_specialized(o):
    # Triton compiles the kernel per class of the row stride, a multiple of 16 or not; one class keeps a graph
    # capture on the binary its warm-up compiled
    return o.stride(0) % 16 == 0


@sglang_route(
    "sglang.srt.models.deepseek_common.amd.deepseek_v4_hip.wo_a_fp8_grid_matmul", versions=_VERSIONS
)
def _wo_a_fp8_grid_matmul(o, wo_a, fp8_grid, emit_fp8=False):
    """V4.1's wo_a on gfx950 when wo_b takes MXFP8 activations, returned as sglang's Mxfp8Activation;
    the bf16 and fp8-grid outputs, a row stride off a multiple of 16, a process without sglang's fork of the
    GEMM, and batch-invariant or deterministic inference (the op's K split depends on the row count) stay on
    sglang."""
    from sglang.srt.models.deepseek_common.amd import deepseek_v4_gfx95_dense as dense
    from sglang.srt.models.deepseek_common.amd.deepseek_v4_hip import wo_a_split_k_allowed

    if (
        fp8_grid
        or not emit_fp8
        or not wo_a_split_k_allowed()
        or not _row_stride_specialized(o)
        or dense._wo_a_fp8_grid_gemm is None
    ):
        return FallbackReason.OUT_OF_CONTRACT
    out = deepseek_v41_wo_a_mxfp8(o, wo_a, storage="strided_rows")
    if isinstance(out, FallbackReason):
        return out
    quantized, scales = out
    return dense.Mxfp8Activation(quantized, scales)


# sglang's verify regime ends here: its small-batch and bf16-bmm paths serve 2-384 rows (MI355X, TP4, weight out of
# the caches: the op's one launch 5.8 against 8.8 us at 6 rows, 19.1 against 20.5 us at 288)
_TP4_VERIFY_MAX_ROWS = 384


@sglang_route("sglang.srt.models.deepseek_v4._apply_wo_a_bf16_matmul", versions=_VERSIONS)
def _apply_wo_a_bf16_matmul(
    o,
    wo_a,
    is_decode,
    is_target_verify=False,
    fuse_mxfp8_quant=False,
    is_prefill=False,
    fast_path=False,
    fp8_grid=False,
    emit_fp8=False,
):
    """V4.1's verify rows at TP4 (two groups a rank), where sglang runs its two-launch small-batch GEMM or a bf16
    bmm and wo_b quantizes the result in a launch of its own: the op's one launch hands wo_b its MXFP8 operand,
    as sglang's Mxfp8Activation. Other row counts, outputs and setups (batch-invariant or deterministic
    inference: the op's K split depends on the row count) stay on sglang."""
    import torch
    from sglang.srt.models.deepseek_common.amd import deepseek_v4_gfx95_dense as dense
    from sglang.srt.models.deepseek_common.amd.deepseek_v4_hip import wo_a_split_k_allowed

    if (
        not (fast_path and is_target_verify and emit_fp8)
        or fp8_grid
        or fuse_mxfp8_quant
        or not 2 <= o.shape[0] <= _TP4_VERIFY_MAX_ROWS
        or o.shape[1:] != (2, 4096)
        or tuple(wo_a.shape) != (2, 1024, 4096)
        or o.dtype != torch.bfloat16
        or wo_a.dtype != torch.bfloat16
        or o.stride(2) != 1
        or o.stride(1) != 4096
        or not _row_stride_specialized(o)
        or not wo_a.is_contiguous()
        or not wo_a_split_k_allowed()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    out = deepseek_v41_wo_a_mxfp8(o, wo_a, storage="strided_rows")
    if isinstance(out, FallbackReason):
        return out
    quantized, scales = out
    return dense.Mxfp8Activation(quantized, scales)


# --- DSpark step metadata -------------------------------------------------------------------------------------

# On SGLang's dsv4 HIP radix backend, in one launch each: a verify's metadata
# (make_forward_metadata_from_raw_verify, about 40 launches of SGLang's) is deepseek_v41_verify_metadata's (or
# monokernels/deepseek_v41_flash's registered start_verify), a draft block's (init_forward_metadata_dspark_draft_block,
# about 12) deepseek_v41_draft_block_metadata's (or deepseek_v41_draft_head's when the draft monokernel enables it on
# a 5-row graph), as SGLang's DSV4Metadata over the op's outputs. The launch also computes the step's SWA write slots
# (and a verify's request row of each token), which SGLang's init_forward_metadata_in_graph asks
# translate_loc_from_full_to_swa (and token_req_indices) for right after: inside that init they answer from the step's
# metadata. Another model, pool or attention setup, and a call of the op's that falls back, stay on SGLang.

_HIP = "sglang.srt.layers.attention.deepseek_v4_backend_hip_radix"
_POOL = "sglang.srt.mem_cache.deepseek_v4_memory_pool"
_PAGE = 256  # a full pool page's positions
# the backend whose init_forward_metadata_in_graph runs, and its forward batch
_IN_GRAPH = contextvars.ContextVar("aklr_deepseek_v41_in_graph", default=None)
# the forward batch's attribute that holds a started verify (registered via ``register_verify_start``)
_VERIFY_STARTED = "_aklr_verify_started"
_DRAFT_STARTED = "_aklr_draft_started"
_VERIFY_START_FN = None
# the step's metadata holds the launch's (KV slots, their SWA slots, request rows or None, request slots or None)
_HELD_SLOTS = "_aklr_slots"
# the ops' row_values, row_slots and sparse_indices, by SGLang's DSV4AttnMetadata fields
_VALUE_FIELDS = (
    "seq_lens_casual",
    "positions_casual",
    "swa_topk_lengths",
    "c4_topk_lengths_raw",
    "c4_topk_lengths_clamp1",
    "c128_topk_lengths_raw",
    "c128_topk_lengths_clamp1",
    "c1_topk_lengths_clamp1",
    "c2_topk_lengths_clamp1",
    "c4_sparse_topk_lengths",
    "c4_sparse_topk_lengths_raw",
    "c1_sparse_topk_lengths",
    "c2_sparse_topk_lengths",
)
_SLOT_FIELDS = ("c4_out_loc", "c128_out_loc", "c1_out_loc", "c2_out_loc")
_SPARSE_FIELDS = (
    "c4_sparse_page_indices",
    "c1_sparse_page_indices",
    "c2_sparse_page_indices",
    "c1_sparse_raw_indices",
    "c2_sparse_raw_indices",
)


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _served(backend) -> bool:
    """Whether the backend is DeepSeek-V4.1-Flash's on the pool the ops were written for: paged SWA (no request
    window, no unified KV), pages of 256, a SWA window of 128 and SGLang's own full-to-SWA translation."""
    if not serves_flash():
        return False
    from sglang.srt.layers.attention.dsv4.unified_kv_gate import is_unified_kv_triton
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    hip, pool = sys.modules[_HIP], backend.token_to_kv_pool
    return (
        pool.request_window is None
        and not is_unified_kv_triton()
        and backend.page_size == _PAGE
        and hip.SWA_WINDOW == 128
        and hip.PAGE_INDEX_ALIGNED_SIZE == 64
        and type(pool).translate_loc_from_full_to_swa
        is DeepSeekV4TokenToKVPool.translate_loc_from_full_to_swa
    )


def _table_pages(backend, max_seq_len: int) -> int | None:
    """The page table's columns where SGLang's (``max_seq_len`` positions of req_to_token) are a column a page of
    req_to_token, as the ops write it; else None."""
    width = backend.req_to_token.shape[1]
    pages = _ceil_div(width, _PAGE)
    return pages if _ceil_div(min(max_seq_len, width), _PAGE) == pages else None


@sglang_route(f"{_HIP}.DeepseekV4HipRadixBackend.make_forward_metadata_from_raw_verify", versions=_VERSIONS)
def _make_forward_metadata_from_raw_verify(self, raw_metadata):
    """A verify graph's metadata (DeepSeek-V4.1-Flash's: low ratios 1 and 2 on index-K pages of 64, no c4 or c128
    compressor) from one deepseek_v41_verify_metadata launch."""
    import torch
    from sglang.srt.layers.attention.dsv4.metadata import PagedIndexerMetadata

    if not _served(self):
        return FallbackReason.OUT_OF_CONTRACT
    hip, pool = sys.modules[_HIP], self.token_to_kv_pool
    seq, req, loc = raw_metadata.seq_lens, raw_metadata.req_pool_indices, raw_metadata.out_cache_loc
    qo, topk = self.target_verify_num_draft_tokens, self.index_topk
    rows, pages = seq.shape[0] * qo, _table_pages(self, self.MAX_SEQ_LEN_FOR_CAPTURE)
    if (
        getattr(pool, "unified_swa_pages", 0)
        or not self.need_compress
        or self.has_c4
        or self.has_c128
        or tuple(self.low_ratios) != (1, 2)
        or tuple(pool.get_index_k_page_size(ratio) for ratio in (1, 2)) != (64, 64)
        or topk % 64
        or pages is None
        or loc is None
        or loc.shape != (rows,)
    ):
        return FallbackReason.OUT_OF_CONTRACT
    i32 = {"dtype": torch.int32, "device": loc.device}
    call = {
        "seq_lens": seq,
        "req_pool_indices": req,
        "out_cache_loc": loc,
        "req_to_token": self.req_to_token,
        "full_to_swa": pool.full_to_swa_index_mapping,
        "sparse_indices": torch.empty((len(_SPARSE_FIELDS), rows, topk), **i32),
        "page_table": torch.empty((rows, pages), **i32),
        "page_table_c1": torch.empty((rows, pages, 4), **i32),
        "page_table_c2": torch.empty((rows, pages, 2), **i32),
        "c128_page_indices": torch.empty((rows, _ceil_div(2 * pages, 64) * 64), **i32),
        "rows_per_request": qo,
    }
    out = _start_verify(self, call)
    if out is None:
        out = deepseek_v41_verify_metadata(**call)
        if isinstance(out, FallbackReason):
            return out
    values, slots, sparse, swa, page_table, page_table_c1, page_table_c2, c128 = out
    core = hip.DSV4AttnMetadata(
        page_size=_PAGE,
        raw_out_loc=loc,
        seq_lens_casual=values[0],
        cuda_int32_kwargs=self.cuda_int32_kwargs,
        positions_casual=values[1],
        page_table=page_table,
        swa_page_indices=swa,
        swa_topk_lengths=values[2],
        index_topk=topk,
        low_ratios=self.low_ratios,
        request_window_layout=None,
    )
    for name, value in (
        *zip(_VALUE_FIELDS[3:], values[3:]),
        *zip(_SLOT_FIELDS, slots),
        *zip(_SPARSE_FIELDS, sparse),
        ("c128_page_indices", c128),
    ):
        setattr(core, name, value)
    for ratio in (0, 1, 2, 4, 128):
        setattr(core, f"c{ratio}_flashmla_metadata", hip._create_flashmla_metadata())
    core.__dict__[_HELD_SLOTS] = (loc, values[13], slots[4], req)
    indexers = {
        f"c{ratio}_indexer_metadata": PagedIndexerMetadata(
            page_size=_PAGE,
            compressed_page_size=pool.get_index_k_page_size(ratio),
            page_table=table.view(rows, -1),
            compressed_seq_lens=lengths,
            use_topk_v2=self.dsa_topk_backend.should_use_topk_v2(),
            compress_ratio=ratio,
        )
        for ratio, table, lengths in ((1, page_table_c1, values[7]), (2, page_table_c2, values[8]))
    }
    return hip.DSV4Metadata(core, None, c4_compress_metadata=None, c128_compress_metadata=None, **indexers)


@sglang_route(
    f"{_HIP}.DeepseekV4HipRadixBackend.init_forward_metadata_dspark_draft_block", versions=_VERSIONS
)
def _init_forward_metadata_dspark_draft_block(
    self, max_seq_len, req_pool_indices, seq_lens, out_cache_loc, block_size
):
    """A draft block's metadata (paged SWA, no SWA ring or valid-from floor) from one
    deepseek_v41_draft_block_metadata launch, its block rows the first of out_cache_loc's slots."""
    import torch

    if not _served(self):
        return FallbackReason.OUT_OF_CONTRACT
    hip, pool = sys.modules[_HIP], self.token_to_kv_pool
    rows, pages = seq_lens.shape[0] * block_size, _table_pages(self, max_seq_len + block_size)
    if (
        getattr(pool, "swa_req_ring_size", None) is not None
        or getattr(pool, "swa_valid_from", None) is not None
        or not self._uses_dspark_draft_window()
        or block_size != self.target_verify_num_draft_tokens
        or pages is None
        or out_cache_loc.dim() != 1
        or out_cache_loc.shape[0] < rows
    ):
        return FallbackReason.OUT_OF_CONTRACT
    out = _start_draft_head(self, seq_lens, req_pool_indices, out_cache_loc, pages, block_size)
    if out is None:
        out = deepseek_v41_draft_block_metadata(
            seq_lens,
            req_pool_indices,
            out_cache_loc[:rows],
            self.req_to_token,
            pool.full_to_swa_index_mapping,
            page_table=torch.empty((rows, pages), dtype=torch.int32, device=out_cache_loc.device),
            rows_per_request=block_size,
        )
        if isinstance(out, FallbackReason):
            return out
    values, swa, page_table = out
    core = hip.DSV4AttnMetadata(
        page_size=_PAGE,
        raw_out_loc=out_cache_loc,
        seq_lens_casual=values[0],
        cuda_int32_kwargs=self.cuda_int32_kwargs,
        positions_casual=values[1],
        page_table=page_table,
        swa_page_indices=swa,
        swa_topk_lengths=values[2],
        index_topk=self.index_topk,
        low_ratios=self.low_ratios,
        request_window_layout=None,
    )
    for name in (
        "c4_sparse_topk_lengths",
        "c4_sparse_topk_lengths_raw",
        "c4_sparse_page_indices",
        "c4_sparse_raw_indices",
        "c4_flashmla_metadata",
        "c128_flashmla_metadata",
    ):
        setattr(core, name, None)
    core.c0_flashmla_metadata = hip._create_flashmla_metadata()
    # the in-graph init translates all of out_cache_loc: the launch's slots where it holds the block's alone
    if out_cache_loc.shape[0] == rows:
        core.__dict__[_HELD_SLOTS] = (out_cache_loc, values[3], None, None)
    return hip.DSV4Metadata(core, None, c4_compress_metadata=None, c128_compress_metadata=None)


@sglang_route(
    f"{_HIP}.DeepseekV4HipRadixBackend.init_forward_metadata_in_graph", versions=_VERSIONS, around=True
)
def _init_forward_metadata_in_graph(orig, self, forward_batch):
    """SGLang's in-graph init, the step's SWA slots and request rows answered from its metadata (``_held``)."""
    # a start that an earlier forward left untaken holds the earlier ids' embeddings
    for started in (_VERIFY_STARTED, _DRAFT_STARTED):
        if hasattr(forward_batch, started):
            delattr(forward_batch, started)
    if not serves_flash():
        return orig(self, forward_batch)
    token = _IN_GRAPH.set((self, forward_batch))
    try:
        return orig(self, forward_batch)
    finally:
        _IN_GRAPH.reset(token)


def register_verify_start(fn) -> None:
    """Register the monokernel's ``start_verify(batch, call)`` hook for in-graph verify metadata init."""
    global _VERIFY_START_FN
    _VERIFY_START_FN = fn


def _start_verify(backend, call: dict):
    """Inside a verify graph's in-graph init, ``call``'s outputs from the launch that also does the model's work up to
    its first layer (registered via ``register_verify_start``); None where that is not served."""
    held, batch = _IN_GRAPH.get() or (None, None)
    if held is not backend or _VERIFY_START_FN is None:
        return None
    return _VERIFY_START_FN(batch, call)


def _held(index: int, of, pool=None):
    """Inside an in-graph init, the launch's SWA slots (``index`` 1, ``of`` the step's KV slots, which a verify's
    raw metadata holds as an int32 copy) or request rows (``index`` 2, ``of`` the step's request slots, the very
    tensor), else None."""
    backend, _ = _IN_GRAPH.get() or (None, None)
    if backend is None or (pool is not None and pool is not backend.token_to_kv_pool):
        return None
    core = getattr(backend.forward_metadata, "core_attn_metadata", None)
    held = None if core is None else core.__dict__.get(_HELD_SLOTS)
    if held is None or held[index] is None:
        return None
    ref = held[0 if index == 1 else 3]
    if of.shape != ref.shape or (index == 2 and of.data_ptr() != ref.data_ptr()):
        return None
    return held[index]


@sglang_route(f"{_POOL}.DeepSeekV4TokenToKVPool.translate_loc_from_full_to_swa", versions=_VERSIONS)
def _translate_loc_from_full_to_swa(self, kv_indices):
    """The step's SWA write slots, int32, which the in-graph init asks for: the launch computed them."""
    got = _held(1, kv_indices, self)
    return FallbackReason.OUT_OF_CONTRACT if got is None else got


@sglang_route(f"{_HIP}.token_req_indices", versions=_VERSIONS)
def _token_req_indices(forward_batch, *, num_tokens=None):
    """A verify's request slot of each token (a dense verify: draft_token_num rows a request), which the in-graph
    init asks for: the launch computed them."""
    if (
        num_tokens is not None
        or not forward_batch.forward_mode.is_target_verify()
        or getattr(forward_batch, "ragged_verify_layout", None) is not None
    ):
        return FallbackReason.OUT_OF_CONTRACT
    got = _held(2, forward_batch.req_pool_indices)
    if got is None or got.numel() != forward_batch.batch_size * int(forward_batch.spec_info.draft_token_num):
        return FallbackReason.OUT_OF_CONTRACT
    return got


# --- DSpark commit KV inject ----------------------------------------------------------------------------------

# A verify's committed target KV into DeepSeek-V4.1-Flash's three draft stages' SWA caches. SGLang's
# TargetHiddenKvInjector._inject_mla makes the committed rows' SWA slots (committed_swa_locations), projects the
# target hidden into each stage's KV and stores each stage's (a fused norm, rope and FP8 store per stage); here all
# of it is one deepseek_v41_draft_commit launch, where the projections are aiter's preshuffled MXFP8 linears.
# Where that op falls back, the slots and the stores are one deepseek_v41_draft_inject launch on SGLang's
# projections; where that one falls back too, SGLang's own slots and stores run on the projections made. Another
# model, pool, draft or commit stays on SGLang.

_INJECTOR = "sglang.srt.speculative.dspark_components.dspark_kv_inject"
_DRAFT_STAGES = 3  # DeepSeek-V4.1-Flash's DSpark draft stages
_RECORD = 584  # a V4 record's bytes: 576 of data, then 8 of scales
# the draft model holds its stages' verdict here
_HELD_STAGES = "_aklr_inject"


class _Stages:
    """The draft stages as the op takes them, or why it cannot (``why``)."""

    def __init__(self, model, pool):
        import torch
        from sglang.srt.layers.attention.dsv4.unified_kv_gate import is_unified_kv_triton

        self.attns = [stage.self_attn for stage in model.stages]
        first = self.attns[0]
        self.why = None
        if len(self.attns) != _DRAFT_STAGES:
            self.why = f"{len(self.attns)} stages"
        elif is_unified_kv_triton():
            self.why = "unified KV"
        elif pool.uniform_fp8 or pool.kv_layout.value != "v4":
            self.why = f"a {pool.kv_layout.value} pool"
        elif any(a.eps != first.eps for a in self.attns):
            self.why = "the stages' eps differ"
        elif any(
            a.kv_norm.weight.dtype != torch.bfloat16 or a.kv_norm.weight.shape != (512,) for a in self.attns
        ):
            self.why = "kv_norm weights not [512] bf16"
        elif any(not torch.equal(a.freqs_cis, first.freqs_cis) for a in self.attns):
            self.why = "the stages' rotary tables differ"
        self.projections = None if self.why is not None else _Projections(model, self.attns)


class _Projections:
    """The draft's projections of the target hidden as deepseek_v41_draft_commit takes them: main_proj and the
    stages' wkv in aiter's (16, 16) shuffle with their block scales, main_norm's weight; else ``why`` it cannot.
    Decided once, as the stages are."""

    def __init__(self, model, attns):
        import torch
        import torch.distributed as dist
        from sglang.kernels.ops.speculative.dspark.dspark_draft_model import _stacked_wkv_weight
        from sglang.srt.runtime_context import get_parallel

        self.tp_size = get_parallel().tp_group.world_size
        first = model.stages[0]
        linears = [first.main_proj, *(a.wkv for a in attns)]
        self.why = None
        self.warmed = set()  # the rows the op was first called at, outside a capture
        if not all(
            getattr(x, "block_fp8_mxfp8_ready", False)
            and getattr(x, "mxfp8_aiter_preshuffled", False)
            and getattr(x, "bias", None) is None
            for x in linears
        ):
            self.why = "a projection not in aiter's preshuffled MXFP8"
            return
        if not dist.is_initialized() or dist.get_world_size() != self.tp_size:
            self.why = "the TP group is not the default process group"
            return
        norm, stacked = first.main_norm, _stacked_wkv_weight(wkv_linears=linears[1:])
        self.weights = {
            "main_proj": first.main_proj.weight.data,
            "main_proj_scale": first.main_proj.weight_scale_mx_e8m0.data,
            "main_norm_weight": norm.weight.data,
            "wkv": stacked.weight.data,
            "wkv_scale": stacked.mxfp8_scale,
        }
        self.main_eps = float(norm.variance_epsilon)
        if any(t is None or not t.is_contiguous() for t in self.weights.values()):
            self.why = "a projection's weight or scales missing or not contiguous"
        elif norm.weight.dtype != torch.bfloat16:
            self.why = "main_norm's weight not bf16"

    def take(self, rows: int) -> bool:
        """Whether the op may be called at ``rows`` rows: its first call makes the ranks' shared buffer, which a
        graph capture cannot."""
        import torch

        if self.why is not None:
            return False
        if rows not in self.warmed:
            if torch.cuda.is_current_stream_capturing():
                return False
            self.warmed.add(rows)
        return True


def _stages(model, pool) -> _Stages | None:
    """The draft model's stages where the op takes them, decided at its first commit outside a graph capture."""
    import torch

    stages = model.__dict__.get(_HELD_STAGES)
    if stages is None:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return None
        stages = model.__dict__[_HELD_STAGES] = _Stages(model, pool)
        if stages.why is not None:
            _LOGGER.info("DeepSeek-V4.1 draft inject: %s, SGLang's store", stages.why)
    return None if stages.why is not None else stages


def _pages(cache, records: int):
    """SGLang's V4 pool buffer, uint8 [pages, page bytes] of ``records`` records a page padded to 576 bytes, as the
    op takes it: a (pages, records, 1, 584) view of its pages; None for another buffer."""
    import torch

    if not (
        cache.dtype == torch.uint8
        and cache.dim() == 2
        and cache.is_contiguous()
        and cache.shape[1] == -(-records * _RECORD // 576) * 576
    ):
        return None
    return cache.as_strided((cache.shape[0], records, 1, _RECORD), (cache.stride(0), _RECORD, _RECORD, 1))


def _aligned(tensors: list) -> list:
    """``tensors``, a copy of each that does not start 16-byte aligned (AKLR's dispatch takes aligned tensors
    alone), the copies in one launch."""
    import torch

    out, dst, src = list(tensors), [], []
    for i, t in enumerate(tensors):
        if t.data_ptr() % 16:
            out[i] = torch.empty_like(t, memory_format=torch.contiguous_format)
            dst.append(out[i])
            src.append(t)
    if src:
        torch._foreach_copy_(dst, src)
    return out


def _stores(model, pool, *, positions, cache_loc, rows_per_request: int):
    """The draft's stages and what both inject ops take for their stores but the commit lengths; None where the ops
    take no stage or pool buffer of these."""
    import torch

    stages = _stages(model, pool)
    if stages is None:
        return None
    caches = [_pages(pool.get_swa_raw_buffer(a.layer_id), pool.swa_page_size) for a in stages.attns]
    if any(cache is None for cache in caches):
        return None
    return stages, {
        **{f"kv_norm_weight_{s}": a.kv_norm.weight.data for s, a in enumerate(stages.attns)},
        "freqs": torch.view_as_real(stages.attns[0].freqs_cis).flatten(-2),
        "positions": positions,
        "cache_loc": cache_loc,
        "full_to_swa": pool.full_to_swa_index_mapping,
        **{f"swa_cache_{s}": cache for s, cache in enumerate(caches)},
        "rows_per_request": rows_per_request,
        "eps": float(stages.attns[0].eps),
    }


def _projected(projections: _Projections, hidden) -> dict:
    """What deepseek_v41_draft_commit takes of ``hidden``'s projections."""
    return {
        "hidden": hidden,
        **projections.weights,
        "tp_size": projections.tp_size,
        "layout": "shuffled_16x16",
        "main_eps": projections.main_eps,
    }


def draft_commit_call(injector, *, hidden, cache_loc, positions, rows_per_request: int) -> dict | None:
    """deepseek_v41_draft_commit's arguments for a verify's commit through SGLang's ``injector``
    (``TargetHiddenKvInjector.inject_target_hidden``), for a launch that makes the commit lengths itself; None where
    ``_inject_mla`` would not come to the op, or SGLang would cut or convert these tensors first."""
    import torch

    pool = injector.draft_model_runner.token_to_kv_pool
    if (
        not serves_flash()
        or not hasattr(pool, "set_swa_key_buffer_radix_fused_norm_rope")
        or getattr(pool, "swa_req_ring_size", None) is not None
        or any(t.dtype != torch.int64 or t.shape != hidden.shape[:1] for t in (cache_loc, positions))
    ):
        return None
    stores = _stores(
        injector.draft_model,
        pool,
        positions=positions,
        cache_loc=cache_loc,
        rows_per_request=rows_per_request,
    )
    if stores is None or not stores[0].projections.take(hidden.shape[0]):
        return None
    return {**_projected(stores[0].projections, hidden), **stores[1]}


@sglang_route(f"{_INJECTOR}.TargetHiddenKvInjector._inject_mla", versions=_VERSIONS)
def _inject_mla(
    self,
    *,
    pool,
    target_hidden,
    cache_loc,
    positions,
    cache_loc_2d,
    commit_lens,
    state_slot=None,
    final_pos=None,
    swa_loc=None,
):
    """A verify's commit (paged SWA, the committed rows of a dense verify) into DeepSeek-V4.1-Flash's draft: the
    projections and the stores in deepseek_v41_draft_commit's one launch, else the projections SGLang makes, then
    deepseek_v41_draft_inject's launch, else SGLang's slots and stores on them."""
    if (
        not serves_flash()
        or swa_loc is not None
        or getattr(pool, "swa_req_ring_size", None) is not None
        or cache_loc_2d is None
        or commit_lens is None
        or cache_loc.numel() != cache_loc_2d.numel()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    model = self.draft_model
    stores = _stores(
        model, pool, positions=positions, cache_loc=cache_loc, rows_per_request=cache_loc_2d.shape[1]
    )
    if stores is None:
        return FallbackReason.OUT_OF_CONTRACT
    stages, shared = stores
    import torch
    from sglang.kernels.ops.speculative.dspark.dspark_draft_model import CommitKvProj

    with torch.inference_mode():
        indices = {"positions": positions, "cache_loc": cache_loc, "commit_lens": commit_lens}
        shared |= dict(zip(indices, _aligned(list(indices.values()))))
        if stages.projections.take(target_hidden.shape[0]):
            out = deepseek_v41_draft_commit(**_projected(stages.projections, target_hidden), **shared)
            if not isinstance(out, FallbackReason):
                return None
        kvs = CommitKvProj.execute(
            main_x=model.project_target_hidden(target_hidden),
            wkv_linears=[a.wkv for a in stages.attns],
            allow_strided_output=True,
        )
        out = deepseek_v41_draft_inject(
            **{f"kv_{s}": kv for s, kv in enumerate(kvs)}, **shared, layout="padded_pages"
        )
        if isinstance(out, FallbackReason):
            # SGLang's slots and stores, on contiguous projections as SGLang makes them on ROCm
            slots = self.committed_swa_loc(
                pool=pool,
                cache_loc=cache_loc,
                positions=positions,
                cache_loc_2d=cache_loc_2d,
                commit_lens=commit_lens,
                state_slot=state_slot,
                final_pos=final_pos,
            )
            model.store_commit_kv(
                kvs=[kv.contiguous() for kv in kvs], swa_loc=slots, positions=positions, pool=pool
            )
    return None


# --- DSpark draft graph head ----------------------------------------------------------------------------------

DRAFT_HEAD_LOGGED: set[str] = set()
_DRAFT_HEAD_ATTR = "_aklr_draft_head"
_FULL_EMBEDDING = "_mono_full_embedding"


class _DraftHead:
    """One rank's DSpark draft model head state: TP size and captured output tensors kept alive."""

    def __init__(self, tp_size: int):
        self.tp_size = tp_size
        self.kept: list = []


def enable_draft_head(model, *, tp_size: int) -> None:
    """Mark ``model`` (``DeepseekV4ForCausalLMDSpark``) so its 5-row graph head may run as one launch."""
    model.__dict__[_DRAFT_HEAD_ATTR] = _DraftHead(tp_size)


def take_draft_head(model, input_ids, forward_batch):
    """The (5, 4, 5120) bf16 residual streams that ``_start_draft_head`` wrote for these ``input_ids``, or None."""
    held = None if forward_batch is None else getattr(forward_batch, _DRAFT_STARTED, None)
    if held is None:
        return None
    delattr(forward_batch, _DRAFT_STARTED)
    saved_model, ids, streams = held
    same = saved_model is model and (ids.data_ptr(), ids.shape) == (input_ids.data_ptr(), input_ids.shape)
    return streams if same else None


def _start_draft_head(backend, seq_lens, req_pool_indices, out_cache_loc, pages: int, block_size: int):
    """Inside a 5-row draft graph's in-graph metadata init (and its eager warmup), ``deepseek_v41_draft_head``'s
    16 B-aligned metadata views and its broadcast residual streams on the batch; None where anything differs."""
    held_backend, batch = _IN_GRAPH.get() or (None, None)
    if (
        held_backend is not backend
        or seq_lens.shape != (1,)
        or block_size != 5
        or out_cache_loc.shape != (5,)
    ):
        return None
    runner = getattr(backend, "model_runner", None)
    model = getattr(runner, "model", None)
    state = None if model is None else model.__dict__.get(_DRAFT_HEAD_ATTR)
    if batch is None or state is None or state.tp_size != 4 or getattr(model, "hc_mult", None) != 4:
        return None
    from sglang.srt.environ import envs

    graph_runner = getattr(runner, "decode_cuda_graph_runner", None)
    if (
        envs.SGLANG_OPT_DSV41_DSPARK_DRAFT_PREP_FORK.get()
        or getattr(graph_runner, "_metadata_prep_fork", None) is not None
    ):
        return None
    ids = getattr(batch, "input_ids", None)
    embed_tokens = getattr(model, "embed_tokens", None)
    table = None if embed_tokens is None else embed_tokens.__dict__.get(_FULL_EMBEDDING)
    import torch

    if (
        getattr(batch, "input_embeds", None) is not None
        or ids is None
        or ids.shape != (5,)
        or ids.dtype != torch.int64
        or not ids.is_contiguous()
        or ids.device != out_cache_loc.device
        or table is None
        or table.dtype != torch.bfloat16
        or table.dim() != 2
        or table.shape[1] != 5120
        or not table.is_contiguous()
        or table.device != out_cache_loc.device
    ):
        return None
    row_values = torch.empty((4, 8), dtype=torch.int32, device=out_cache_loc.device)
    page_table = torch.empty((5, pages), dtype=torch.int32, device=out_cache_loc.device)
    streams = table.new_empty((5, 4, 5120))
    got = deepseek_v41_draft_head(
        seq_lens,
        req_pool_indices,
        out_cache_loc,
        backend.req_to_token,
        backend.token_to_kv_pool.full_to_swa_index_mapping,
        ids,
        table,
        row_values,
        page_table,
        rows_per_request=5,
        streams=streams,
    )
    if isinstance(got, FallbackReason):
        return None
    row_values, swa, page_table, streams = got
    if torch.cuda.is_current_stream_capturing():
        state.kept.append((row_values, swa, page_table, streams))
        if "draft head 5" not in DRAFT_HEAD_LOGGED:
            DRAFT_HEAD_LOGGED.add("draft head 5")
            _LOGGER.info("aklr: DSpark draft graph of 5 rows: its head in one launch")
    setattr(batch, _DRAFT_STARTED, (model, ids, streams))
    return [row_values[r, :5] for r in range(4)], swa, page_table
