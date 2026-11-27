"""Check variant (order moe__few_tokens__01_1): the delivered kernel 5d5b47d0fbd5c2ba with its fold OFF -- three
graph nodes: aiter's MXFP4 BM16 routing sort (mxfp4_moe_sort, which also zeroes `out`), stage 1 built with
fold=False reading the sort's sorted_expert_ids / num_valid_ids / m_indices, and the same stage 2.

Original docstring: MXFP4 fused MoE (257 experts, top-9, model_dim 6144, inter_dim 256) in two FlyDSL kernels.

Serves 8, 16, 32 and 64 tokens; the token count M is a compile-time constant of stage 1.

Stage 1, one CTA per (16-row expert block, 256-column gate/up n-block): every CTA
rebuilds in LDS the padded per-expert sort of the M*9 routed items from topk_ids
(LDS histogram, wave scan, rank of this block's expert), the n-block-0 CTA of each
block publishes that block's sorted_token_ids, sorted_weights and expert id
(block 0 also num_valid_ids), and the whole grid zeroes `out`. Each CTA then
gathers its 16 hidden rows, quantizes them to MXFP4 inline (e8m0 per 32), runs
the gate/up GEMM against the 16x16-preshuffled w1 with MFMA scale instructions,
applies silu(gate) * up and writes the MXFP4 intermediate and its shuffled e8m0
scales in sorted-row order. At M = 32 the tile order is grouped per XCD.

Stage 2, 24 CTAs per 16-row block: the down GEMM of the intermediate against the
preshuffled w2, each row scaled by its routing weight and accumulated into `out`
with bf16x2 atomic adds. One stage-2 binary serves every M.
"""

import functools
import types

import torch

from .g1_fold import compile_gemm1_a4w4_fold, gemm1_grid
from .g2_port import compile_gemm2_a4w4_port

_MODEL_DIM = 6144
_INTER_DIM = 256
_N_EXPERTS = 257
_TOPK = 9
_BM = 16
_BN = 256
_BK = 256
_N_TOKENS = frozenset((4, 8, 16, 32, 64, 128, 256, 512))  # check variant: 4, 128, 256, 512 added
# token count -> stage-1 XCD swizzle group depth; absent means no swizzle
_G1_XCD = types.MappingProxyType({32: 2})
# scratch sub-buffer alignment, bytes
_ALIGN = 256


@functools.cache
def _stage2():
    return compile_gemm2_a4w4_port(
        BM=_BM,
        use_nt=True,
        NE=_N_EXPERTS,
        N_OUT=_MODEL_DIM,
        epilog="atomic",
        D_INTER=_INTER_DIM,
        D_INTER_REAL=None,
        BN=_BN,
        BK=_BK,
        xcd_swizzle=0,
    )


@functools.cache
def _plan(n_tokens):
    """Both launchers, the stage-1 grid, the m-block count and the scratch layout for M tokens."""
    if n_tokens not in _N_TOKENS:
        raise ValueError(f"n_tokens={n_tokens} is not one of {sorted(_N_TOKENS)}")
    items = n_tokens * _TOPK
    active = min(_N_EXPERTS, items)
    max_sorted = (items + active * (_BM - 1) + _BM - 1) // _BM * _BM
    n_blocks = max_sorted // _BM
    stage1 = compile_gemm1_a4w4_fold(
        _BM,
        True,
        True,
        D_HIDDEN=_MODEL_DIM,
        D_INTER=_INTER_DIM,
        NE=_N_EXPERTS,
        TOPK=_TOPK,
        BN=_BN,
        BK=_BK,
        interleave=False,
        xcd_swizzle=_G1_XCD.get(n_tokens, 0),
        kstages=2,
        kastages=0,
        fold=False,
        M_CONST=0,
        splitk=1,
        splitk_aux=(4, 5),
        nfuse=1,
        splitk_p16=0,
        splitk_rows=min(n_tokens, _BM),
        krot=0,
        xbody=0,
        xres=0,
        splitk_rd=0,
        item=0,
    )
    grid1 = gemm1_grid(
        n_tokens, _BM, NE=_N_EXPERTS, TOPK=_TOPK, INTER=_INTER_DIM, BN=_BN, SK=1, NF=1
    )
    if grid1 != n_blocks * (2 * _INTER_DIM // _BN):
        raise ValueError(f"stage-1 grid {grid1} does not cover {n_blocks} m-blocks")
    # intermediate e8m0 scales: max_sorted * 64 bytes in rows of D_INTER/32 bytes,
    # the row count rounded up to 32
    scale_cols = _INTER_DIM // 32
    scale_rows = (max_sorted * 64 + scale_cols - 1) // scale_cols
    scale_rows = (scale_rows + 31) // 32 * 32
    sizes = (
        max_sorted * 4,  # sorted_token_ids, i32
        max_sorted * 4,  # sorted_weights, f32
        n_blocks * 4,  # sorted_expert_ids, i32
        2 * 4,  # num_valid_ids, i32[2]
        max_sorted * (_INTER_DIM // 2),  # intermediate, MXFP4 bytes
        scale_rows * scale_cols,  # intermediate e8m0 scales
        n_tokens * (_MODEL_DIM // 2),  # stage-1 A operand slot (unread under inline quant)
        1,  # stage-2 output-scale slot (unread by the atomic epilogue)
    )
    offsets = []
    total = 0
    for size in sizes:
        offsets.append(total)
        total += (size + _ALIGN - 1) // _ALIGN * _ALIGN
    return stage1, _stage2(), grid1, n_blocks, total, tuple(offsets)


def run(
    *,
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    w1_scale,
    w2_scale,
    activation,
    quant_type,
    doweight_stage1,
    gate_mode,
    act_quant,
    expert_mask,
    beta,
    linear_beta,
    out_dtype,
    out,
):
    stage1, stage2, grid1, n_blocks, ws_bytes, offsets = _plan(hidden_states.shape[0])
    n_tokens = hidden_states.shape[0]
    from aiter.fused_moe import _adaptive_moe_sort

    sorted_t, sorted_w, sorted_e, nvalid, _buf, m_ind, _rev = _adaptive_moe_sort(
        topk_ids, topk_weights, _N_EXPERTS, _TOPK, _BM, _MODEL_DIM,
        atomic=True, emit_aux=True, output=out,
    )
    if _buf.data_ptr() != out.data_ptr():
        raise RuntimeError("the sort did not take `out` as its zeroed buffer")
    ws = torch.empty(ws_bytes, dtype=torch.uint8, device=hidden_states.device)
    base = ws.data_ptr()
    sorted_ids = base + offsets[0]
    sorted_weights = base + offsets[1]
    sorted_expert_ids = base + offsets[2]
    num_valid_ids = base + offsets[3]
    inter = base + offsets[4]
    inter_scale = base + offsets[5]
    a_slot = base + offsets[6]
    out_scale_slot = base + offsets[7]
    stream = torch.cuda.current_stream(hidden_states.device).cuda_stream
    stage1(
        a_slot,
        0,
        w1.data_ptr(),
        w1_scale.data_ptr(),
        sorted_e.data_ptr(),
        nvalid.data_ptr(),
        m_ind.data_ptr(),
        n_tokens,
        grid1,
        inter,
        inter_scale,
        hidden_states.data_ptr(),
        topk_ids.data_ptr(),
        topk_weights.data_ptr(),
        sorted_t.data_ptr(),
        sorted_w.data_ptr(),
        out.data_ptr(),
        0,
        0,
        stream,
    )
    stage2(
        inter,
        inter_scale,
        w2.data_ptr(),
        w2_scale.data_ptr(),
        sorted_e.data_ptr(),
        nvalid.data_ptr(),
        sorted_t.data_ptr(),
        sorted_w.data_ptr(),
        n_tokens,
        n_blocks,
        out.data_ptr(),
        out_scale_slot,
        stream,
    )
