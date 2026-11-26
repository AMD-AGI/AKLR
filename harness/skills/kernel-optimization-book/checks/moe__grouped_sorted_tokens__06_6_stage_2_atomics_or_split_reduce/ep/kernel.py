"""Kimi K3's SiTUv2 fused MoE with MXFP4 weights and MXFP8 activations on aiter's FlyDSL two-stage path, TP8 and EP8.

The routes are sorted into per-expert blocks by the FlyDSL sorting kernel, which also zeroes ``out``; under an expert
mask a route to another rank's expert is dropped there. The tokens are quantized to MXFP8 with their scales in
sorted-row order. Stage 1 multiplies by the gate and up rows, applies SiTUv2 and quantizes the result to MXFP8 in its
epilogue, one row per sorted route. Stage 2 (the layout GEMM) multiplies by the down rows and either adds each
weighted route into ``out`` with atomics or writes it to a per-route buffer that a reduction sums in a fixed order.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .moe_kernels import (
    _run_compiled,
    _run_moe_reduction,
    flydsl_moe_stage1,
    flydsl_moe_stage2,
    pick_flydsl_stage2_tile_k,
)
from .moe_sorting import flydsl_moe_sorting_fwd
from .mx_quant import build_mx_quant_module, build_zero_module
from .mx_quant_sort import build_mx_quant_sort_module
from .mxfp4_gemm_common import FP8OUT_PITCH_ALIGN, fp8out_row_bytes, fp8out_scale_blk
from .mxmoe_dispatcher import mxfp4_moe_gemm2

# TP8 up to 1024 tokens: stage-1 waves per EU and XCD swizzle aiter's tuned table picks per token count
_TP8_SMALL = {
    8: (3, 0),
    12: (4, 4),
    16: (4, 4),
    24: (3, 0),
    32: (3, 0),
    40: (4, 0),
    48: (4, 0),
    56: (4, 0),
    60: (4, 0),
    64: (4, 0),
    80: (3, 0),
    96: (3, 0),
    112: (3, 0),
    893: (4, 0),
}


def _layout2(
    bm,
    bn,
    bk,
    epilog,
    nt=False,
    spart=None,
    fp8_route=False,
    epf=0,
    lanes=0,
    tsplit=(1, 0),
):
    """Stage 2 on the layout GEMM: tile, epilogue and the knobs aiter's kernel names carry. ``fp8_route`` (reduce
    only) writes each route row as MXFP8 and leaves the routing weight to the reduction; ``epf``, ``lanes`` and
    ``tsplit`` are ``mxfp4_moe_gemm2``'s ``g2_epf``, ``g2_lanes`` and ``g2_tsplit``."""
    return {
        "kind": "layout",
        "BM": bm,
        "BN": bn,
        "BK": bk,
        "epilog": epilog,
        "use_nt": nt,
        "SBM": bm,
        "spart": spart,
        "fp8_route": fp8_route,
        "epf": epf,
        "lanes": lanes,
        "tsplit": tsplit,
    }


def _plan(tokens, inter):
    """Sort block rows, stage-1 tiles and knobs, and stage 2. ``grid_m="routes"`` launches the stage-1 m-block rows
    the expected routing fills; stage 1 strides over any further ones the sort filled.
    """
    if inter <= 512:  # TP8
        if tokens <= 1024:
            waves, xcd = _TP8_SMALL.get(tokens, (3, 0))
            stage1 = {
                "tile_m": 32,
                "tile_n": 128,
                "tile_k": 256,
                "waves_per_eu": waves,
                "b_nt": 2,
                "xcd_swizzle": xcd,
            }
            return 32, stage1, _layout2(32, 256, 128, "atomic", nt=True)
        stage1 = {
            "tile_m": 64,
            "tile_n": 128,
            "tile_k": 256,
            "waves_per_eu": 2,
            "b_nt": 0,
            "xcd_swizzle": 4,
        }
        return 64, stage1, _layout2(64, 256, 128, "reduce", spart=3201, fp8_route=True)
    if tokens <= 1024:
        stage1 = {
            "tile_m": 32,
            "tile_n": 256,
            "tile_k": 512,
            "waves_per_eu": 3,
            "b_nt": 2,
            "xcd_swizzle": 0,
        }
        return (
            32,
            stage1,
            _layout2(
                32, 256, 128, "atomic", nt=True, epf=1, spart=801, tsplit=(3, 1512)
            ),
        )
    if tokens <= 4096:
        stage1 = {
            "tile_m": 64,
            "tile_n": 256,
            "tile_k": 256,
            "waves_per_eu": 2,
            "b_nt": 3,
            "xcd_swizzle": 0,
            "grid_m": "routes",
            "occupancy": 2,
            "a_jit": True,
        }
        return (
            64,
            stage1,
            _layout2(
                64, 256, 128, "atomic", nt=True, spart=801, lanes=64, tsplit=(2, 768)
            ),
        )
    stage1 = {
        "tile_m": 64,
        "tile_n": 128,
        "tile_k": 256,
        "waves_per_eu": 4,
        "b_nt": 0,
        "xcd_swizzle": 0,
    }
    return 64, stage1, _layout2(64, 256, 128, "atomic")


def _ptr(t):
    # torch allocations are 16-byte aligned; typed loads in the kernel need that stated
    return flyc.from_c_void_p(fx.Uint8, t.data_ptr(), assumed_align=16)


@functools.cache
def _quantize(cols, per_route=False, topk=1):
    return build_mx_quant_sort_module(cols, per_route, topk)


@functools.cache
def _token_quant(cols):
    return build_mx_quant_module(cols)


@functools.cache
def _zero():
    return build_zero_module()


def _zero_(t):
    n = t.numel() * t.element_size() // 4
    _run_compiled(_zero(), (_ptr(t), n, -(-n // 256), torch.cuda.current_stream()))


def _quantize_tokens(x, sorted_ids, num_valid_ids, padded):
    """MXFP8 token rows of ``x``, quantized once each, and their e8m0 scales in sorted-row order."""
    tokens, cols = x.shape
    q = torch.empty(tokens, cols, dtype=torch.float8_e4m3fn, device=x.device)
    token_scale = torch.empty(tokens, cols // 32, dtype=torch.uint8, device=x.device)
    tiles = -(-padded // 32)
    scale = torch.empty(tiles * 32, cols // 32, dtype=torch.uint8, device=x.device)
    _run_compiled(
        _token_quant(cols),
        (
            _ptr(x),
            _ptr(q),
            _ptr(token_scale),
            _ptr(scale),
            _ptr(sorted_ids),
            _ptr(num_valid_ids),
            tokens,
            tiles,
            torch.cuda.current_stream(),
        ),
    )
    return q, scale.view(torch.float8_e8m0fnu)


def _quantize_sorted(
    x, rows, cols, sorted_ids, num_valid_ids, tokens, padded, per_route, topk
):
    """MXFP8 rows of ``x`` and their e8m0 scales in sorted-row order, as the GEMMs read them."""
    q = torch.empty(rows, cols, dtype=torch.float8_e4m3fn, device=x.device)
    scale = torch.zeros(
        -(-padded // 32) * 32, -(-cols // 256) * 8, dtype=torch.uint8, device=x.device
    )
    _run_compiled(
        _quantize(cols, per_route, topk),
        (
            _ptr(x),
            _ptr(q),
            _ptr(scale),
            _ptr(sorted_ids),
            _ptr(num_valid_ids),
            tokens,
            padded,
            torch.cuda.current_stream(),
        ),
    )
    return q, scale.view(torch.float8_e8m0fnu)


def forward(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    w1_scale,
    w2_scale,
    expert_mask,
    beta,
    linear_beta,
    out,
    plan,
):
    """The two-stage MoE with an explicit plan: (sort block rows, stage-1 knobs, stage-2 choice)."""
    tokens, dim = hidden_states.shape
    inter = w1.shape[1] // 2
    topk = topk_ids.shape[1]
    n_experts = expert_mask.shape[0] if expert_mask is not None else w1.shape[0]
    block_m, stage1, stage2 = plan
    device = hidden_states.device

    padded = topk_ids.numel() + n_experts * block_m - topk
    sorted_ids = torch.empty(padded, dtype=torch.int32, device=device)
    sorted_weights = torch.empty(padded, dtype=torch.float32, device=device)
    sorted_expert_ids = torch.empty(
        -(-padded // block_m), dtype=torch.int32, device=device
    )
    num_valid_ids = torch.empty(2, dtype=torch.int32, device=device)
    local = w1.shape[0]
    # only the local experts receive rows, so the GEMMs size their grids from this bound
    local_padded = topk_ids.numel() + local * block_m - topk
    fused = False
    if expert_mask is not None and local < n_experts:
        # sort over the local experts alone; where it can, the sort also quantizes the tokens and zeroes ``out``
        q = torch.empty(tokens, dim, dtype=torch.float8_e4m3fn, device=device)
        token_scale = torch.empty(tokens, dim // 32, dtype=torch.uint8, device=device)
        a_scale = torch.empty(
            -(-local_padded // 32) * 32, dim // 32, dtype=torch.uint8, device=device
        )
        fused = flydsl_moe_sorting_fwd(
            topk_ids,
            topk_weights,
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            out,
            local,
            block_m,
            None,
            None,
            remap_mask=expert_mask,
            token_quant=(
                hidden_states.view(torch.int32),
                q.view(torch.int32),
                token_scale.view(torch.int32),
                a_scale.view(torch.int32),
            ),
        )
        if fused:
            a1, a1_scale = q, a_scale.view(torch.float8_e8m0fnu)
    else:
        flydsl_moe_sorting_fwd(
            topk_ids,
            topk_weights,
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            out,
            n_experts,
            block_m,
            expert_mask,
            None,
        )
    padded = local_padded
    sorted_ids = sorted_ids[:padded]
    sorted_weights = sorted_weights[:padded]
    sorted_expert_ids = sorted_expert_ids[: -(-padded // block_m)]
    if not fused:
        a1, a1_scale = _quantize_tokens(
            hidden_states, sorted_ids, num_valid_ids, padded
        )
    if stage1.get("grid_m") == "routes":
        stage1 = dict(
            stage1, grid_m=local + -(-tokens * topk * local // (n_experts * block_m))
        )
    layout = stage2["kind"] == "layout"
    common1 = dict(
        a=a1,
        w1=w1,
        sorted_token_ids=sorted_ids,
        sorted_expert_ids=sorted_expert_ids,
        num_valid_ids=num_valid_ids,
        topk=topk,
        a_dtype="fp8",
        b_dtype="fp4",
        act="situv2",
        situ_beta=float(beta),
        situ_linear_beta=float(linear_beta),
        w1_scale=w1_scale,
        a1_scale=a1_scale,
        sorted_weights=None,
        use_async_copy=True,
        k_batch=1,
        gate_mode="interleave",
        topk_ids=topk_ids,
        **{k: v for k, v in stage1.items()},
    )
    if layout:
        # SiTUv2 and the MXFP8 quantization of its output in stage 1's epilogue, one row per sorted route
        inter_q, inter_scale = flydsl_moe_stage1(
            out=None, out_dtype="fp8", v2_output_layout=True, **common1
        )
        epilog = stage2["epilog"]
        fp8_route = epilog == "reduce" and stage2["fp8_route"]
        scale_blk = fp8out_scale_blk(dim)
        if fp8_route:
            row = fp8out_row_bytes(
                dim, scale_blk=scale_blk, pitch_align=FP8OUT_PITCH_ALIGN
            )
            target = torch.empty(tokens * topk, row, dtype=torch.uint8, device=device)
        elif epilog == "reduce":
            target = torch.empty(tokens, topk, dim, dtype=out.dtype, device=device)
        else:
            target = out
        if epilog == "reduce" and expert_mask is not None:
            _zero_(target)  # routes to other ranks' experts are never written
        mxfp4_moe_gemm2(
            inter_sorted_quant=inter_q.view(torch.uint8),
            inter_sorted_shuffled_scale=inter_scale.view(torch.uint8),
            w2_u8=w2.view(torch.uint8),
            w2_scale_u8=w2_scale.view(torch.uint8),
            sorted_expert_ids=sorted_expert_ids,
            cumsum_tensor=num_valid_ids,
            sorted_token_ids=sorted_ids,
            sorted_weights=sorted_weights,
            out=target,
            M_logical=tokens,
            max_sorted=inter_q.shape[0],
            NE=w2.shape[0],
            D_HIDDEN=dim,
            D_INTER=inter,
            topk=topk,
            BM=stage2["BM"],
            BN=stage2["BN"],
            BK=stage2["BK"],
            use_nt=stage2["use_nt"],
            a_dtype="fp8",
            b_dtype="fp4",
            epilog=epilog,
            SBM=stage2["SBM"],
            persist=False,
            g2_spart=stage2["spart"],
            out_dtype="fp8" if fp8_route else "bf16",
            g2_epf=stage2["epf"],
            g2_lanes=stage2["lanes"],
            g2_tsplit=stage2["tsplit"],
        )
        if fp8_route:
            # stage 2 left the routing weight out of the fp8 rows; the reduction applies it
            _run_moe_reduction(
                target,
                out,
                tokens,
                topk,
                dim,
                expert_mask=expert_mask,
                topk_ids=topk_ids,
                is_fp8=True,
                topk_weights=topk_weights,
                fp8_scale_blk=scale_blk,
                fp8_pitch_align=FP8OUT_PITCH_ALIGN,
            )
        elif epilog == "reduce":
            _run_moe_reduction(
                target,
                out,
                tokens,
                topk,
                dim,
                expert_mask=expert_mask,
                topk_ids=topk_ids,
            )
        return out

    h = torch.empty(tokens, topk, inter, dtype=torch.bfloat16, device=device)
    flydsl_moe_stage1(out=h, out_dtype="bf16", **common1)
    a2, a2_scale = _quantize_sorted(
        h, tokens * topk, inter, sorted_ids, num_valid_ids, tokens, padded, True, topk
    )
    flydsl_moe_stage2(
        inter_states=a2.view(tokens, topk, inter),
        w2=w2,
        sorted_token_ids=sorted_ids,
        sorted_expert_ids=sorted_expert_ids,
        num_valid_ids=num_valid_ids,
        out=out,
        topk=topk,
        tile_k=pick_flydsl_stage2_tile_k(inter),
        a_dtype="fp8",
        b_dtype="fp4",
        out_dtype="bf16",
        mode="atomic",
        w2_scale=w2_scale,
        a2_scale=a2_scale,
        sorted_weights=sorted_weights,
        expert_mask=expert_mask,
        topk_ids=topk_ids,
        tile_m=stage2["tile_m"],
        tile_n=stage2["tile_n"],
        b_nt=stage2["b_nt"],
    )
    return out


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
    plan = _plan(hidden_states.shape[0], w1.shape[1] // 2)
    return forward(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
        expert_mask,
        beta,
        linear_beta,
        out,
        plan,
    )
