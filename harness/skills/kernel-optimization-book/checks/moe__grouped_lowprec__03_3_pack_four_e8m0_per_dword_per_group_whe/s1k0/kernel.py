"""Expert-parallel MXFP4 fused MoE (a8w4, gate/up interleaved, clamped SwiGLU) for gfx950: one FlyDSL prelude
(routing sort, ``out`` zeroing, MXFP8 quant) then aiter's FlyDSL GEMMs, each workgroup's K loop started at a
rotated k-tile so the workgroups streaming weights at once spread over the memory channels."""

import functools
import inspect
import re

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T

from . import buffer_ops
from . import mixed_moe_gemm_2stage_common as _gemm_common
from .aiter_stubs import dtypes
from .moe_common import GateMode
from .moe_kernels import (
    _flydsl_moe_stage1_impl,
    _flydsl_moe_stage2_impl,
    get_flydsl_kernel_params,
)
from .mx_types import MX_DEFAULT_ROUND_MODE, MxDtypeInt
from .quant_utils import emit_mx_e8m0_scale
from .tensor_shim import _run_compiled, ptr_arg, ptr_buf_tensor

_P_THREADS = 1024  # prelude workgroup width
_P_TPW = 8  # tokens per prelude workgroup; their routes fit one wave
_WAVE = 64
_E_SLOTS = 64  # LDS slots per expert table, so at most this many local experts
_HIST_LEN = 2 * _E_SLOTS + _WAVE
_LOC_LEN = _E_SLOTS + _WAVE


@fx.struct
class _PreludeStorage:
    # hist: routes per expert of earlier workgroups, then of the rest, then per-lane dummies for dropped routes.
    hist: fx.Array[fx.Int32, _HIST_LEN, 16]
    loc: fx.Array[fx.Int32, _LOC_LEN, 16]  # rank of each own route in its expert, then per-lane dummies
    start: fx.Array[fx.Int32, _E_SLOTS, 16]
    padded: fx.Array[fx.Int32, _E_SLOTS, 16]
    pos: fx.Array[fx.Int32, _WAVE, 16]  # sorted row of each own route, negative if dropped


def _build_prelude(M, topk, global_E, E, block_m, cols, n_pad):
    """Each workgroup histograms every local route redundantly, so all agree on the padded expert offsets without
    waiting on each other; it then places its own tokens' routes, zeroes their ``out`` rows and quantizes them,
    writing each e8m0 scale to every sorted row of the token. Workgroup e < E also writes expert e's padding."""
    assert global_E == 4 * _WAVE and E <= _E_SLOTS
    row_thr = cols // 8  # threads per hidden_states row, one dwordx4 load each
    row_log2 = row_thr.bit_length() - 1
    assert 2 * row_thr == _P_THREADS and (1 << row_log2) == row_thr
    rpw = _P_TPW * topk
    assert rpw <= _WAVE
    n_routes = M * topk
    n_it = (n_routes + _P_THREADS - 1) // _P_THREADS
    n_wg = max((M + _P_TPW - 1) // _P_TPW, E)
    sentinel = (topk << 24) | M
    bm_log2 = block_m.bit_length() - 1
    assert (1 << bm_log2) == block_m
    n_groups = cols // 32
    n32 = (n_groups + 7) // 8 * 8 * 32
    row_v4 = cols * 2 // 16
    n_zero_it = _P_TPW * row_v4 // _P_THREADS
    assert n_zero_it * _P_THREADS == _P_TPW * row_v4
    n_pass = _P_TPW * row_thr // _P_THREADS
    pad_thr = 16  # threads per padding row, each zeroing n_groups / pad_thr scales
    assert n_groups % pad_thr == 0

    def scale_off(row, grp):
        # Byte of (sorted row, MX column group) in the preshuffled e8m0 layout the GEMMs read.
        return (
            (row >> 5) * n32
            + (grp >> 3) * 256
            + (grp & 3) * 64
            + (row & 15) * 4
            + ((grp >> 2) & 1) * 2
            + ((row >> 4) & 1)
        )

    @flyc.kernel(known_block_size=[_P_THREADS, 1, 1])
    def prelude_kernel(
        x: fx.Pointer,
        topk_ids: fx.Pointer,
        topk_w: fx.Pointer,
        expert_mask: fx.Pointer,
        n_local: fx.Pointer,
        sorted_ids: fx.Pointer,
        sorted_w: fx.Pointer,
        sorted_e: fx.Pointer,
        num_valid: fx.Pointer,
        a1: fx.Pointer,
        a1_scale: fx.Pointer,
        out: fx.Pointer,
    ):
        g = fx.block_idx.x
        tid = fx.thread_idx.x
        lane = tid & (_WAVE - 1)
        lds = fx.SharedAllocator().allocate(_PreludeStorage).peek()
        hist = lds.hist.ptr
        loc = lds.loc.ptr
        st = lds.start.ptr
        pd = lds.padded.ptr
        posb = lds.pos.ptr
        ids_p = ptr_buf_tensor(topk_ids)
        w_p = ptr_buf_tensor(topk_w, elem=fx.Float32)
        mask_p = ptr_buf_tensor(expert_mask)
        nlt_p = ptr_buf_tensor(n_local)
        sid_p = ptr_buf_tensor(sorted_ids, num_records_bytes=fx.Int32(n_pad * 4))
        sw_p = ptr_buf_tensor(sorted_w, elem=fx.Float32, num_records_bytes=fx.Int32(n_pad * 4))
        se_p = ptr_buf_tensor(sorted_e)
        nv_p = ptr_buf_tensor(num_valid)
        scale_i8_ptr = fx.inttoptr(
            fx.PointerType.get(T.i8, address_space=fx.AddressSpace.Global, alignment=1),
            fx.Int64(fx.ptrtoint(a1_scale)),
        )
        x_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(fx.ptrtoint(x)), num_records_bytes=fx.Int64(M * cols * 2)
        )
        a1_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(fx.ptrtoint(a1)), num_records_bytes=fx.Int64(M * cols)
        )
        out_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(fx.ptrtoint(out)), num_records_bytes=fx.Int64(M * cols * 2)
        )

        # Issue every hidden_states load first; a token's liveness is read from its sorted rows later.
        col_t = tid & (row_thr - 1)
        xs = []
        for p in range_constexpr(n_pass):
            tok = g * _P_TPW + p * 2 + (tid >> row_log2)
            xs.append(buffer_ops.buffer_load(x_rsrc, tok * (cols // 2) + col_t * 4, vec_width=4, dtype=T.i32))

        eids = []
        for it in range_constexpr(n_it):
            r = tid + it * _P_THREADS
            if const_expr((it + 1) * _P_THREADS > n_routes):
                r = (r < n_routes).select(r, fx.Int32(0))
            eids.append(ids_p[r])
        r_loc = g * rpw + (tid < rpw).select(tid, fx.Int32(0))
        r_loc = (r_loc < n_routes).select(r_loc, fx.Int32(0))
        eid_loc = ids_p[r_loc]
        w_loc = w_p[r_loc]
        nlt = nlt_p[fx.Int32(0)]
        # Ballot the expert mask so every wave holds all of it in SGPRs.
        bw = []
        for k in range_constexpr(global_E // _WAVE):
            mk = mask_p[lane + _WAVE * k]
            bw.append(fx.Int64(fx.rocdl.ballot(T.i64, mk != 0)))
        pc1 = fx.Int32(fx.math.ctpop(bw[0]))
        pc2 = pc1 + fx.Int32(fx.math.ctpop(bw[1]))
        pc3 = pc2 + fx.Int32(fx.math.ctpop(bw[2]))

        def lid_of(e):
            w = e >> 6
            bit = fx.Int64(e & 63)
            b = (w == 0).select(bw[0], (w == 1).select(bw[1], (w == 2).select(bw[2], bw[3])))
            base = (w == 0).select(fx.Int32(0), (w == 1).select(pc1, (w == 2).select(pc2, pc3)))
            below = fx.Int32(fx.math.ctpop(b & ((fx.Int64(1) << bit) - fx.Int64(1))))
            isset = ((b >> bit) & fx.Int64(1)) != fx.Int64(0)
            return isset.select(base + below, fx.Int32(-1))

        zero_v4 = fx.Vector.filled(4, 0, fx.Int32)
        for z in range_constexpr(n_zero_it):
            idx = g * (_P_TPW * row_v4) + z * _P_THREADS + tid
            buffer_ops.buffer_store(zero_v4, out_rsrc, idx * 4)

        if tid < _HIST_LEN:
            hist[tid] = fx.Int32(0)
        if tid < _LOC_LEN:
            loc[tid] = fx.Int32(0)
        gpu.barrier()

        def _atomic_inc(base_ptr, slot):
            return llvm.AtomicRMWOp(
                llvm.AtomicBinOp.add,
                (base_ptr + slot).llvm_ptr,
                fx.Int32(1).ir_value(),
                llvm.AtomicOrdering.monotonic,
                syncscope="workgroup",
                alignment=4,
            ).result

        dummy = fx.Int32(E) + lane
        first = g * rpw
        for it in range_constexpr(n_it):
            r = tid + it * _P_THREADS
            tok = r // topk
            lid = lid_of(eids[it])
            keep = (lid >= 0) & (tok < nlt)
            if const_expr((it + 1) * _P_THREADS > n_routes):
                keep = keep & (r < n_routes)
            slot = (r < first).select(lid, lid + _E_SLOTS)
            _atomic_inc(hist, keep.select(slot, lane + 2 * _E_SLOTS))
        lid_l = lid_of(eid_loc)
        r_l = g * rpw + tid
        keep_l = (lid_l >= 0) & ((r_l // topk) < nlt) & (tid < rpw) & (r_l < n_routes)
        old_l = fx.Int32(_atomic_inc(loc, keep_l.select(lid_l, dummy)))
        gpu.barrier()

        if tid < E:
            start = fx.Int32(0)
            total = fx.Int32(0)
            for e_ in range_constexpr(E):
                c_e = hist[fx.Int32(e_)] + hist[fx.Int32(e_ + _E_SLOTS)]
                p_e = ((c_e + (block_m - 1)) >> bm_log2) << bm_log2
                start = start + (tid > e_).select(p_e, fx.Int32(0))
                total = total + p_e
            c = hist[tid] + hist[tid + _E_SLOTS]
            st[tid] = start
            pd[tid] = ((c + (block_m - 1)) >> bm_log2) << bm_log2
            if g == 0:
                if tid == 0:
                    nv_p[fx.Int32(0)] = total
                    nv_p[fx.Int32(1)] = nlt
        gpu.barrier()

        # This workgroup's routes.
        lsafe = keep_l.select(lid_l, fx.Int32(0))
        pos = st[lsafe] + hist[lsafe] + old_l
        pos = keep_l.select(pos, fx.Int32(n_pad))
        tok_l = r_l // topk
        sid_p[pos] = ((r_l - tok_l * topk) << 24) | tok_l
        sw_p[pos] = w_loc
        if tid < rpw:
            posb[tid] = keep_l.select(pos, fx.Int32(-1))

        # Expert g: block ids, padding rows and their zero scales.
        if g < E:
            st_e = st[g]
            pd_e = pd[g]
            c_e = hist[g] + hist[g + _E_SLOTS]
            b0 = st_e >> bm_log2
            nb = pd_e >> bm_log2
            for j in range(tid, nb, _P_THREADS):
                se_p[b0 + j] = g
            j = tid // pad_thr
            row = st_e + c_e + j
            if j < pd_e - c_e:
                if tid % pad_thr == 0:
                    sid_p[row] = fx.Int32(sentinel)
                    sw_p[row] = fx.Float32(0.0)
                for q in range_constexpr(n_groups // pad_thr):
                    scale_i8_ptr[fx.Int32(scale_off(row, tid % pad_thr + pad_thr * q))] = fx.Int8(0)
        gpu.barrier()

        # Quantize this workgroup's live tokens.
        c0_f32 = fx.Float32(0.0)
        for p in range_constexpr(n_pass):
            tl = p * 2 + (tid >> row_log2)
            tok = g * _P_TPW + tl
            any_l = fx.Int32(-1)
            for s_ in range_constexpr(topk):
                any_l = any_l & posb[fx.Int32(tl * topk + s_)]
            live = any_l >= 0
            v = fx.Vector(xs[p]).bitcast(fx.BFloat16).extf(T.vec(8, T.f32))
            local_max = c0_f32
            for vi in range_constexpr(8):
                local_max = local_max.maximumf(fx.math.absf(v[vi]))
            for sh in [1, 2]:
                local_max = local_max.maximumf(local_max.shuffle_xor(fx.Int32(sh), fx.Int32(_WAVE)))
            e8m0 = fx.Int32(
                emit_mx_e8m0_scale(
                    local_max.ir_value(), mode=MX_DEFAULT_ROUND_MODE, dtype=MxDtypeInt.FP8_E4M3
                )
            )
            qs = ((fx.Int32(254) - e8m0) << fx.Int32(23)).bitcast(fx.Float32)
            halves = []
            for h in range_constexpr(4):
                pk = fx.rocdl.cvt_pk_fp8_f32(
                    T.i32,
                    (v[2 * h] * qs).ir_value(),
                    (v[2 * h + 1] * qs).ir_value(),
                    fx.Int32(0).ir_value(),
                    0,
                )
                halves.append(fx.Int32(pk).to(fx.Int16))
            packed = fx.Vector.from_elements(halves, dtype=fx.Int16).bitcast(fx.Int32)
            tok_c = (tok < M).select(tok, fx.Int32(0))
            buffer_ops.buffer_store(packed, a1_rsrc, tok_c * (cols // 4) + col_t * 2, mask=live)
            if live & ((tid & 3) == 0):
                for s in range_constexpr(topk):
                    prow = posb[fx.Int32(tl * topk + s)]
                    if prow >= 0:
                        scale_i8_ptr[fx.Int32(scale_off(prow, col_t >> 2))] = e8m0.to(fx.Int8)

    @flyc.jit
    def launch(
        x: fx.Pointer,
        topk_ids: fx.Pointer,
        topk_w: fx.Pointer,
        expert_mask: fx.Pointer,
        n_local: fx.Pointer,
        sorted_ids: fx.Pointer,
        sorted_w: fx.Pointer,
        sorted_e: fx.Pointer,
        num_valid: fx.Pointer,
        a1: fx.Pointer,
        a1_scale: fx.Pointer,
        out: fx.Pointer,
        stream: fx.Stream,
    ):
        prelude_kernel(
            x,
            topk_ids,
            topk_w,
            expert_mask,
            n_local,
            sorted_ids,
            sorted_w,
            sorted_e,
            num_valid,
            a1,
            a1_scale,
            out,
        ).launch(grid=(n_wg, 1, 1), block=(_P_THREADS, 1, 1), stream=stream)

    return launch


# aiter's heuristic stage-1 kernel without `_bnt0`: non-temporal w1 loads beat it, other wave counts, tile_n and
# XCD swizzles did not.
_STAGE1_KERNEL = "flydsl_moe1_afp8_wfp4_bf16_t64x128x256_w3_gui_fp8"

# K-loop start step per (m-block, N-tile); stage 2 gains from an odd N step on top of the m step, stage 1 does not.
_S1_ROT = (3, 0)
_S2_ROT = (1, 1)

_WRAP_K2 = " % arith.constant(int(inter_dim), index=True)"

_S2_ROT_EDITS = (
    (
        "return k_py // scale_pack_k // 128",
        "return ((kf_start + arith.constant(k_py, index=True))" + _WRAP_K2 + ")"
        " // arith.constant(scale_pack_k * 128, index=True)",
    ),
    (
        "k0 = arith.index(0)\n",
        "kf_start = ((bx * arith.constant(_ROT_M, index=True) + by * arith.constant(_ROT_N, index=True))"
        " % arith.constant(int(inter_dim) // tile_k, index=True)) * arith.constant(tile_k, index=True)\n"
        "{ind}k0 = kf_start\n",
    ),
    ("k0_bk = k0\n", "k0_bk = k0 // b_byte_div\n"),
    ("next_k1 = k_iv + tile_k\n", "next_k1 = (kf_start + k_iv + tile_k)" + _WRAP_K2 + "\n"),
    ("next_k2 = k_iv + c2_tile_k\n", "next_k2 = (kf_start + k_iv + c2_tile_k)" + _WRAP_K2 + "\n"),
    (
        "k_tail1 = (k_in + tile_k - 1) // tile_k * tile_k - tile_k\n",
        "k_tail1 = (kf_start + (k_in + tile_k - 1) // tile_k * tile_k - tile_k)" + _WRAP_K2 + "\n",
    ),
    ('f"{cumul_tag}{xcd_tag}{acc_tag}"', 'f"{cumul_tag}{xcd_tag}{acc_tag}_krot{_ROT_M}x{_ROT_N}"'),
)

_WRAP_K1 = " % arith.constant(k_dim, index=True)\n"
_S1_ROT_EDITS = (
    (
        "body_k_base_idx = k_base_idx\n",
        "body_k_base_idx = ((expert_idx * arith.constant(_ROT_M, index=True) + by * arith.constant(_ROT_N, index=True))"
        " % arith.constant(k_dim // tile_k, index=True)) * arith.constant(tile_k, index=True)\n",
    ),
    (
        "abs_k = body_k_base_idx + arith.constant(next_k_load, index=True)\n",
        "abs_k = (body_k_base_idx + arith.constant(next_k_load, index=True))" + _WRAP_K1,
    ),
    (
        "if const_expr(use_async_copy and next_k_dma_py < int(k_dim)):\n",
        "abs_k_dma = abs_k_dma"
        + _WRAP_K1
        + "{ind}if const_expr(use_async_copy and next_k_dma_py < int(k_dim)):\n",
    ),
    (
        "k1 = body_k_base_idx + arith.constant(tile_k, index=True)\n",
        "k1 = (body_k_base_idx + arith.constant(tile_k, index=True))" + _WRAP_K1,
    ),
    ("k_tail1 = body_k_base_idx + k_tail_rel\n", "k_tail1 = (body_k_base_idx + k_tail_rel)" + _WRAP_K1),
    (
        '{heterogeneous_tag}_v{kernel_version}"',
        '{heterogeneous_tag}_v{kernel_version}_krot{_ROT_M}x{_ROT_N}_k0scale"',
    ),
    # Probe (kbcheck): every K step reloads the first k-tile's A and B scales, so the scale loads stay but their
    # addresses no longer move with K; the output is wrong by design. What it saves is the scale tax.
    (
        "def prefetch_ab_scale_tile(base_k, ku_packed_limit=k_unroll_packed):\n",
        "def prefetch_ab_scale_tile(base_k, ku_packed_limit=k_unroll_packed):\n"
        "{ind}    base_k = body_k_base_idx // arith.constant(pack_K * 128, index=True)\n",
    ),
)


@functools.cache
def _builder_rot(stage, rot):
    """aiter's stage-``stage`` builder with each m-block's K loop started at k-tile ``(m*rot[0] + n*rot[1]) % nK``
    and wrapped, so the workgroups streaming weights at once do not all hit the same address bits; the per-tile
    sum order stays fixed."""
    name = f"compile_mixed_moe_gemm{stage}_common"
    src = inspect.getsource(getattr(_gemm_common, name))
    for old, new in _S1_ROT_EDITS if stage == 1 else _S2_ROT_EDITS:
        assert src.count(old) == 1, old
        if "{ind}" in new:
            ind = re.search(r"\n([ \t]*)" + re.escape(old), src).group(1)
            new = new.replace("{ind}", ind)
        src = src.replace(old, new)
    ns = dict(_gemm_common.__dict__)
    ns["_ROT_M"], ns["_ROT_N"] = rot
    exec(compile(src, _gemm_common.__file__, "exec"), ns)
    return ns[name]


@functools.cache
def _s2_compile_rot(rot, b_dtype, **kw):
    assert b_dtype in ("fp4", "fp8")
    return _builder_rot(2, rot)(b_dtype=b_dtype, **kw)


@functools.cache
def _s1_compile_rot(rot, b_dtype, gate_mode, k_batch, **kw):
    assert b_dtype in ("fp4", "fp8") and k_batch == 1
    return _builder_rot(1, rot)(b_dtype=b_dtype, gate_mode=GateMode(gate_mode), k_batch=k_batch, **kw)


@functools.cache
def _plan(M, topk, E, global_E, model_dim, inter_dim, device_index):
    # Stage 1 goes through aiter's impl directly (as its wrapper would) so the compiler can be the K-rotated one.
    p = get_flydsl_kernel_params(_STAGE1_KERNEL)
    stage1 = functools.partial(
        _flydsl_moe_stage1_impl,
        tile_m=p["tile_m"],
        tile_n=p["tile_n"],
        tile_k=p["tile_k"],
        a_dtype=p["a_dtype"],
        b_dtype=p["b_dtype"],
        out_dtype=p["out_dtype"],
        act="silu",
        persist_m=0,
        use_async_copy=True,
        k_batch=p.get("k_batch", 1),
        waves_per_eu=p.get("waves_per_eu", 3),
        b_nt=p.get("b_nt", 2),
        gate_mode=p.get("gate_mode", "separated"),
        a_scale_one=p.get("a_scale_one", False),
        xcd_swizzle=p.get("xcd_swizzle", 0),
        k_wave=p.get("k_wave", 1),
        _compile_kernel=functools.partial(_s1_compile_rot, _S1_ROT),
    )
    stage2 = functools.partial(
        _flydsl_moe_stage2_impl,
        tile_m=64,
        tile_n=128,
        tile_k=256,
        a_dtype="fp8",
        b_dtype="fp4",
        out_dtype="bf16",
        mode="atomic",
        persist=None,
        _compile_kernel=functools.partial(_s2_compile_rot, _S2_ROT),
    )
    block_m = 64  # the sort block: both GEMMs' tile_m
    assert p["tile_m"] == block_m, p["tile_m"]
    max_num_tokens_padded = int(M * topk + global_E * block_m - topk)
    max_num_m_blocks = (max_num_tokens_padded + block_m - 1) // block_m
    # Upper bound on live sort blocks for ANY routing: at most M*topk local routes, plus < block_m padding
    # rows for each of the E local experts. Both GEMM grids are sized from the length of sorted_expert_ids, so
    # handing them only this prefix drops the workgroups that could never find a valid block.
    n_blk_live = min((M * topk + E * block_m + block_m - 1) // block_m, max_num_m_blocks)
    prelude = _build_prelude(M, topk, global_E, E, block_m, model_dim, max_num_tokens_padded)
    return stage1, stage2, block_m, max_num_tokens_padded, max_num_m_blocks, n_blk_live, prelude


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
    num_local_tokens,
    beta,
    linear_beta,
    swiglu_limit,
    out_dtype,
    out,
):
    M, topk = topk_ids.shape
    E = w1.shape[0]
    model_dim = w2.shape[1]
    inter_dim = w2.shape[2] * 2
    global_E = expert_mask.numel()
    device = topk_ids.device
    stage1, stage2, block_m, n_pad, n_blocks, n_blk_live, prelude = _plan(
        M, topk, E, global_E, model_dim, inter_dim, device.index
    )

    sorted_ids = torch.empty(n_pad, dtype=torch.int32, device=device)
    sorted_weights = torch.empty(n_pad, dtype=torch.float32, device=device)
    sorted_expert_ids = torch.empty(n_blocks, dtype=torch.int32, device=device)
    num_valid_ids = torch.empty(2, dtype=torch.int32, device=device)
    if num_local_tokens is None:
        num_local_tokens = torch.full((1,), M, dtype=torch.int32, device=device)
    a1 = torch.empty((M, model_dim), dtype=dtypes.fp8, device=device)
    a1_scale = torch.empty(
        ((n_pad + 31) // 32 * 32, (model_dim // 32 + 7) // 8 * 8), dtype=dtypes.fp8_e8m0, device=device
    )
    _run_compiled(
        prelude,
        ptr_arg(hidden_states),
        ptr_arg(topk_ids),
        ptr_arg(topk_weights),
        ptr_arg(expert_mask),
        ptr_arg(num_local_tokens),
        ptr_arg(sorted_ids),
        ptr_arg(sorted_weights),
        ptr_arg(sorted_expert_ids),
        ptr_arg(num_valid_ids),
        ptr_arg(a1),
        ptr_arg(a1_scale),
        ptr_arg(out),
        torch.cuda.current_stream(),
    )

    live_expert_ids = sorted_expert_ids[:n_blk_live]
    limit = None if swiglu_limit is None else float(swiglu_limit)
    a2, a2_scale = stage1(
        a=a1,
        w1=w1,
        sorted_token_ids=sorted_ids,
        sorted_expert_ids=live_expert_ids,
        num_valid_ids=num_valid_ids,
        out=None,
        topk=topk,
        a1_scale=a1_scale,
        w1_scale=w1_scale.view(dtypes.fp8_e8m0),
        sorted_weights=None,
        swiglu_limit=limit,
        situ_beta=1.0,
        situ_linear_beta=1.0,
    )
    a2 = a2.view(M, topk, -1)
    stage2(
        a2,
        w2,
        sorted_ids,
        live_expert_ids,
        num_valid_ids,
        out,
        topk,
        w2_scale=w2_scale.view(dtypes.fp8_e8m0),
        a2_scale=a2_scale,
        sorted_weights=sorted_weights,
        sort_block_m=block_m,
    )
