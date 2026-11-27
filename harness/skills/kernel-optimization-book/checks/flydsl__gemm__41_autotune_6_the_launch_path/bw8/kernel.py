"""FlyDSL port of `gemm_a8w8_blockwise_scaled_blk128x128_nt_obfloat16_bshuf16x16_asraw_n4096_k8192`.

out[m, n] = sum_k (a[m,k] * Sa[m, k//128]) * (W[n,k] * Sb[n//128, k//128]), bf16 out.

* `b` is the AITER shuffle_weight(16,16) payload (fp8).  Its byte layout is
  offset(n, k) = (n//16)*16*K + (k//64)*1024 + ((k//16)%4)*256 + (n%16)*16 + k%16,
  which is exactly the hierarchical "preshuffle B" layout used below.
* `a_scale` is the raw column-major payload: Sa[i, kb] lives at flat index kb*M + i,
  so consecutive rows of one K-block are contiguous (vec4 loads).
* Main loop: tile_k = 128 = scale block.  For each K tile the MFMAs (gfx950
  16x16x128 fp8, unit e8m0 scales) accumulate into a temporary fragment which
  is then folded into the fp32 accumulator as acc += tmp * (Sa[row] * Sb).
"""

import functools
import math

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import math as math_d
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl._mlir.dialects import vector as mlir_vector
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl._mlir.dialects import llvm as llvm_d
from flydsl.expr import arith as fx_arith
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import BFloat16, Float8E4M3FN, Float32, Int32, T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.typing import as_ir_value

N_CONST = 4096
K_CONST = 8192
SCALE_BLK = 128
M_MAX = 65536

# B register-ring depth on the split-K configs (2 = B(k+2) issued after tile k's
# MFMAs).  3/4/8 measured neutral at M<=32 and 1-2 us slower at M=64/128.
B_DEPTH_SK = 2
# (dsrd_preload, dvmem_preload) per (tile_m, tile_n, tile_k) for gfx950 fp8.
# dvmem: (64,128) 4 of its 6 loads up front (6 -> 4 cut M>=1024 by 3-7 %; 2 is
# far worse, 3/5 no better); (32,128) 2 of 5 (M=512 -4 %).  dsrd counts A reads
# first: the comb reads are issued after the MFMAs (see pipeline_2stage).
_PRELOAD = {
    (32, 64, 128): (6, 6),
    (32, 128, 128): (6, 2),
    (64, 64, 128): (8, 4),
    (64, 128, 128): (6, 4),
    (64, 256, 128): (8, 4),  # (8,2)/(8,6)/(6,4) within noise at M=4096
    (96, 128, 128): (8, 8),
    (128, 64, 128): (6, 6),
    (128, 128, 128): (8, 8),
    (128, 256, 128): (6, 6),
    (256, 128, 128): (6, 6),
}

# kgroups > 1 overrides (2 waves/SIMD from the two K-groups).  At M=512:
# (6,4) 34.8 us, (8,6) 36.6, (4,2) 33.4, (2,2) 33.7; M=256 flat (25.8-26.3).
_PRELOAD_KG = {(64, 128, 128): (2, 1)}

# ── minimal raw buffer helpers (scale loads) ─────────────────────────────────
def _unwrap(value):
    if hasattr(value, "ir_value") and not isinstance(value, ir.Value):
        return value.ir_value()
    depth = 0
    while depth < 10 and not isinstance(value, ir.Value):
        if hasattr(value, "_value"):
            value = value._value
        elif hasattr(value, "value"):
            value = value.value
        else:
            break
        depth += 1
    return value


def _i32c(v):
    return _unwrap(std_arith.ConstantOp(T.i32, ir.IntegerAttr.get(T.i32, v)).result)


def _make_rsrc(tensor, nbytes):
    from flydsl._mlir.dialects import fly as _fly

    raw = _unwrap(tensor)
    base_ptr = _fly.extract_aligned_pointer_as_index(ir.Type.parse("!llvm.ptr"), raw)
    flags = _i32c((7 << 12) | (4 << 15))
    stride = _unwrap(std_arith.ConstantOp(T.i16, ir.IntegerAttr.get(T.i16, 0)).result)
    nrec = _unwrap(std_arith.ConstantOp(T.i64, ir.IntegerAttr.get(T.i64, int(nbytes))).result)
    return rocdl_d.MakeBufferRsrcOp(ir.Type.parse("!llvm.ptr<8>"), base_ptr, stride, nrec, flags).result


def _load_f32(rsrc, elem_offset, vec_width):
    off = elem_offset
    if hasattr(off, "ir_value"):
        off = off.ir_value()
    off = _unwrap(off)
    if isinstance(off.type, ir.IndexType):
        off = _unwrap(std_arith.IndexCastOp(T.i32, off).result)
    off = _unwrap(std_arith.MulIOp(off, _i32c(4)).result)
    rtype = T.f32 if vec_width == 1 else ir.VectorType.get([vec_width], T.f32)
    return rocdl_d.RawPtrBufferLoadOp(rtype, rsrc, off, _i32c(0)).result


# ── split-K: last-arriving CTA reduces the fp32 partial planes ───────────────
CPOL_COHERENT = 0x1 | 0x10


def _atomic_add_agent(addr_i64, val):
    ptr = llvm_d.IntToPtrOp(llvm_d.PointerType.get(address_space=1), fx_arith.unwrap(addr_i64)).result
    return llvm_d.AtomicRMWOp(
        llvm_d.AtomicBinOp.add,
        ptr,
        fx_arith.unwrap(val),
        llvm_d.AtomicOrdering.monotonic,
        syncscope=fx.rocdl.SyncScope.Agent,
    ).res


def _semaphore_addr(semaphore, bid_x, bid_y, tiles_n):
    idx = fx.Int32(bid_x) * tiles_n + fx.Int32(bid_y)
    return fx.Int64(fx.ptrtoint(fx.get_iter(semaphore))) + fx.Int64(idx) * fx.Int64(4)


def _iv(x):
    if hasattr(x, "ir_value") and not isinstance(x, ir.Value):
        x = x.ir_value()
    return _unwrap(x)


def _splitk_frag_reduce_impl(semaphore, flag_ptr, tid, bid_x, bid_y, tiles_n, split_k, finish):
    # No agent-scope fences: on gfx942/950 a release fence is a whole-L2
    # writeback (buffer_wbl2 sc1) and an acquire fence a whole-L2 invalidate
    # (buffer_inv sc1), ~2.5-3.5 us per launch here.  They only matter for
    # non-coherent accesses; every workspace store and reduce load uses
    # CPOL_COHERENT (sc0 sc1 = system-coherent, write-through / cache-missing),
    # every wave has drained vmcnt(0) before the barrier that precedes the
    # semaphore atomic, and the reduce loads (issued by `finish`) run only after
    # the atomic's result has passed through LDS + barrier.
    if tid == fx.Int32(0):
        arrival = fx.Int32(
            _atomic_add_agent(_semaphore_addr(semaphore, bid_x, bid_y, tiles_n), fx.Int32(1))
        )
        is_last = (arrival == fx.Int32(split_k - 1)).select(fx.Int32(1), fx.Int32(0))
        fx.ptr_store(Vec.from_elements([is_last], Int32), flag_ptr)
    gpu.barrier()

    is_last = Vec(fx.make_view(flag_ptr, fx.make_layout(1, 1)).load())[0]
    if is_last != fx.Int32(0):
        finish()
        if tid == fx.Int32(0):
            _atomic_add_agent(
                _semaphore_addr(semaphore, bid_x, bid_y, tiles_n), fx.Int32(-split_k)
            )


_splitk_frag_reduce = ASTRewriter.transform(_splitk_frag_reduce_impl)


def _splitk_frag_reduce_g_impl(semaphore, flag_ptr, tid, bid_x, bid_y, tiles_n, split_k, finish, gate):
    # kgroups > 1 variant: only K-group 0 (gate != 0) runs the peer reduce.
    if tid == fx.Int32(0):
        arrival = fx.Int32(
            _atomic_add_agent(_semaphore_addr(semaphore, bid_x, bid_y, tiles_n), fx.Int32(1))
        )
        is_last = (arrival == fx.Int32(split_k - 1)).select(fx.Int32(1), fx.Int32(0))
        fx.ptr_store(Vec.from_elements([is_last], Int32), flag_ptr)
    gpu.barrier()

    is_last = Vec(fx.make_view(flag_ptr, fx.make_layout(1, 1)).load())[0]
    if (is_last & gate) != fx.Int32(0):
        finish()
        if tid == fx.Int32(0):
            _atomic_add_agent(
                _semaphore_addr(semaphore, bid_x, bid_y, tiles_n), fx.Int32(-split_k)
            )


_splitk_frag_reduce_g = ASTRewriter.transform(_splitk_frag_reduce_g_impl)


def _gated_impl(gate, fn):
    if gate != fx.Int32(0):
        fn()


_gated = ASTRewriter.transform(_gated_impl)


NUM_XCD = 8
XCD_REMAP = True


def _xcd_remap(bx, by, bz, gx, gy, sk):
    """Bijective block-id permutation so each XCD owns a contiguous (by, bz) panel.

    Hardware dispatches workgroup lin = bx + gx*(by + gy*bz) to XCD lin % 8.  With
    the identity mapping every XCD touches every B column-block (each fetched from
    HBM once per XCD).  Here XCD x owns panels p in [x*ppx, (x+1)*ppx) with
    p = bz + sk*by, and walks all bx inside them, so B traffic drops ~8x.  bz is
    the fastest panel index so all K-slices of one output tile stay on one XCD
    (the split-K reduce then reads its peers' partials from the local L2; putting
    by fastest instead scattered slices across XCDs and cost 15-30% at M<=256).
    """
    total_p = gy * sk
    ppx = total_p // NUM_XCD
    if (not XCD_REMAP) or total_p % NUM_XCD or (ppx & (ppx - 1)) or (sk & (sk - 1)):
        return bx, by, bz
    lin = fx.Int32(bx) + fx.Int32(by) * gx + fx.Int32(bz) * (gx * gy)
    xcd = lin & (NUM_XCD - 1)
    local = lin >> (NUM_XCD.bit_length() - 1)
    p = xcd * ppx + (local & (ppx - 1))
    new_x = local >> (ppx.bit_length() - 1)
    new_z = p & (sk - 1)
    new_y = p >> (sk.bit_length() - 1)
    return new_x, new_y, new_z


COMB_LDS = True
# kgroups > 1: group g takes k-tiles g, g+KG, ... (else a contiguous 1/KG slice).
KG_INTERLEAVE = True
RING_HOIST = True
# rocdl.waves_per_eu per (tile_m, tile_n, split_k); absent = compiler default.
# (64,128,1): natural 188 VGPR (2 waves/SIMD) -> 158 VGPR, no scratch, at 3.
# 4 spills (112 B scratch).  Re-check VGPR/scratch if the tile changes.
# (64,256,1) is left at the default: 248 VGPR, no scratch, 2 waves/SIMD
# (wpe=2 gives 238 VGPR and times the same; without the fold ring it was 280).
_WAVES_PER_EU = {(64, 128, 1): 3}


def _pick_tiles(m):
    """(tile_m, tile_n, split_k, kgroups) per M (measured per M on MI355X).

    kgroups=2 (8-wave WG, two K-groups reduced through LDS): M=512 (64,128,1,2)
    36.5 -> 33.4 us (drops the split-K partials), M=256 (64,128,2,2) 26.8 -> 26.0.
    Losers/neutral: kg=2 at M=64/128 (split 4 neutral, split 2 +10 %), tile_m=32
    with kg=2/4 at M=128..512, (64,128,2,2) at M=512.

    M<=16 (16,128,8) beat (16,64,8) by ~5%; M=128 (64,128,4) beat (64,64,4) ~8%;
    M=256/512 (64,128,2) beat (64,64,2)/(32,128,1) ~10%.  Measured losers:
    (64,128,8) at 128 (+37%), 128x128 / 256x128 / 128x64 tiles at M>=256,
    split-K at M=1024, (32,64,8)/(32,128,4) at 32, (64,128,4)/(32,128,4) at 64.
    M>1024: (64,256,1) with the comb fold ring beat (64,128,1) by ~7% at
    M=2048/4096; at M=1024 (256 WGs, 1 per CU) it lost ~5-9%.
    """
    if m <= 16:
        return 16, 128, 8, 1
    if m <= 32:
        return 32, 64, 4, 1
    if m <= 64:
        return 64, 64, 4, 1
    if m <= 128:
        return 64, 128, 4, 1
    if m <= 256:
        return 64, 128, 2, 2
    if m <= 512:
        return 64, 128, 1, 2
    if m <= 1024:
        return 64, 128, 1, 1
    return 64, 256, 1, 1


@functools.lru_cache(maxsize=64)
def _compile(M, tile_m, tile_n, split_k=1, waves_per_eu=None, kgroups=1):
    N = N_CONST
    K = K_CONST
    tile_k = 128
    layout_elem = Float8E4M3FN
    elem_bytes = 1
    num_tiles = K // split_k // tile_k
    # kgroups > 1: the WG holds kgroups independent 4-wave groups, each running
    # the 256-thread pipeline over a disjoint 1/kgroups of the WG's k-tiles; the
    # groups' accumulators are summed through LDS before the epilogue.
    KG = kgroups
    wg_threads = 256 * KG
    nt = num_tiles // KG
    out_elem_cls = Float32 if split_k > 1 else BFloat16
    out_elem_bytes = 4 if split_k > 1 else 2
    m_repeat = tile_m // 16
    num_waves = 4
    n_per_wave = tile_n // num_waves
    num_acc_n = n_per_wave // 16
    acc_size = m_repeat * num_acc_n * 4
    total_threads = 256
    a_load_bytes = 16
    num_a_loads = (tile_m * tile_k * elem_bytes) // total_threads // a_load_bytes
    num_b_loads = (tile_n * tile_k * elem_bytes) // total_threads // 16
    num_ds_load = (tile_m * tile_k * elem_bytes) // 64 // 16
    num_gmem_loads = num_a_loads + num_b_loads
    dsrd_preload, dvmem_preload = _PRELOAD.get((tile_m, tile_n, tile_k), (0, 0))
    if kgroups > 1:
        dsrd_preload, dvmem_preload = _PRELOAD_KG.get(
            (tile_m, tile_n, tile_k), (dsrd_preload, dvmem_preload)
        )
    # The g2s A copy covers (total_threads * 16 / tile_k) rows; at tile_m = 16 that is
    # 32 rows, so each stage must hold the copy footprint or stage 1's spill lands
    # in whatever follows it in LDS (the comb table).
    a_lds_elems = max(tile_m, total_threads * a_load_bytes // tile_k) * tile_k
    sa_vec4 = (M % 4) == 0
    single_nb = tile_n <= SCALE_BLK
    sk = K // SCALE_BLK
    # B prefetched two tiles ahead (into the stage just consumed) on the split-K
    # configs; measured neutral-to-negative on the split_k=1 (64x128) path.
    B_AHEAD2 = split_k > 1
    # B register-ring depth: on the split-K configs B(k+B_DEPTH) is issued into
    # the stage tile k just consumed, so B_DEPTH B tiles are in flight per wave.
    B_DEPTH = min(B_DEPTH_SK, nt) if B_AHEAD2 else 2
    B_DEPTH = max(B_DEPTH, 2)
    UNROLL = B_DEPTH if B_DEPTH % 2 == 0 else 2 * B_DEPTH
    # comb-in-LDS: the prologue stages comb[kt, row] = Sa[row, kt] * Sb[kt] for the
    # whole K-slice of this WG in LDS; the loop reads it with ds_read_b128.
    # tile_n = 256: two Sb column-blocks per tile; wave w's subtile ni sits at
    # column (w + num_waves*ni)*16, i.e. in block ni // 2 for every wave.
    USE_COMB = COMB_LDS and tile_m > 16 and (single_nb or tile_n == 2 * SCALE_BLK)
    n_cblk = 1 if single_nb else tile_n // SCALE_BLK
    comb_elems = n_cblk * tile_m * num_tiles
    num_ds_load_sched = num_ds_load + (m_repeat * n_cblk if USE_COMB else 0)
    if USE_COMB:
        assert (comb_elems & (comb_elems - 1)) == 0 and (tile_m & (tile_m - 1)) == 0
    # Fold ring (tile_n = 256): the tile is NH half-tiles of SCALE_BLK columns that
    # share the A reads; each half's MFMAs and fold reuse one half-size frag_T, so
    # only one half's temporaries and comb vectors are live at a time.
    RING = USE_COMB and n_cblk > 1
    NH = n_cblk if RING else 1
    tile_nh = tile_n // NH
    acc_size_h = acc_size // NH
    if RING:
        assert split_k == 1
    if KG > 1:
        assert USE_COMB and not RING and single_nb and num_tiles % KG == 0

    @fx.struct
    class SharedStorage:
        if KG > 1:
            a: fx.Array[layout_elem, KG * 2 * a_lds_elems, 16]
            red: fx.Array[Float32, KG * 256 * acc_size, 16]
        else:
            a0: fx.Array[layout_elem, a_lds_elems, 16]
            a1: fx.Array[layout_elem, a_lds_elems, 16]
        if USE_COMB:
            comb: fx.Array[Float32, comb_elems, 16]
        if split_k > 1:
            split_flag: fx.Array[Int32, 1, 4]

    @flyc.kernel
    def kernel_gemm(
        arg_c: fx.Tensor,
        arg_out: fx.Tensor,
        arg_semaphore: fx.Tensor,
        arg_a: fx.Tensor,
        arg_b: fx.Tensor,
        arg_scale_a: fx.Tensor,
        arg_scale_b: fx.Tensor,
        i32_m: fx.Int32,
        tiled_copy_g2s: fx.TiledCopy,
    ):
        tid = fx.thread_idx.x
        raw_bx, raw_by, raw_bz = fx.block_idx
        bid_x, bid_y, bid_z = _xcd_remap(
            raw_bx, raw_by, raw_bz, (M + tile_m - 1) // tile_m, N // tile_n, split_k
        )
        k_off = fx.Int32(bid_z) * num_tiles
        ltid = tid
        k_off_g = k_off
        grp = None
        if const_expr(KG > 1):
            ltid = fx.Int32(tid) & 255
            grp = fx.Int32(rocdl_d.ReadfirstlaneOp(T.i32, _iv(fx.Int32(tid) >> 8)).result)
            k_off_g = k_off + grp * nt
            if const_expr(KG_INTERLEAVE):
                k_off_g = k_off + grp

        _scale_atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, layout_elem))
        tiled_mma = fx.make_tiled_mma(
            _scale_atom,
            fx.make_layout((1, 4, 1), (0, 1, 0)),
            fx.make_tile(None, None, fx.make_layout((32, 4), (1, 32))),
        )

        gA = fx.rocdl.make_buffer_tensor(
            arg_a, max_size=False, num_records_bytes=fx.Int64(M * K)
        )
        gB = fx.rocdl.make_buffer_tensor(arg_b)
        c_tensor = arg_c
        if const_expr(split_k > 1):
            c_tensor = fx.Tensor(
                fx.make_view(
                    fx.add_offset(fx.get_iter(arg_c), fx.Int64(bid_z) * fx.Int64(M * N)),
                    fx.make_layout((M_MAX, N), (N, 1)),
                )
            )
        gC = fx.rocdl.make_buffer_tensor(
            c_tensor, max_size=False, num_records_bytes=fx.Int64(M * N * out_elem_bytes)
        )

        tA = fx.flat_divide(gA, fx.make_tile(tile_m, tile_k))[None, None, bid_x, None]
        tB = fx.flat_divide(gB, fx.make_tile(tile_n, tile_k))[None, None, bid_y, None]
        tC = fx.flat_divide(gC, fx.make_tile(tile_m, tile_n))[None, None, bid_x, bid_y]
        if const_expr(RING):
            tB_hs = [
                fx.flat_divide(gB, fx.make_tile(tile_nh, tile_k))[None, None, fx.Int32(bid_y) * NH + h, None]
                for h in range_constexpr(NH)
            ]
            tC_hs = [
                fx.flat_divide(gC, fx.make_tile(tile_m, tile_nh))[None, None, bid_x, fx.Int32(bid_y) * NH + h]
                for h in range_constexpr(NH)
            ]

        buf_copy = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), layout_elem)
        uni_copy = fx.make_copy_atom(fx.UniversalCopy128b(), layout_elem)

        thr_mma = tiled_mma.thr_slice(ltid)
        thr_g2s = tiled_copy_g2s.get_slice(ltid)
        thr_s2r = fx.make_tiled_copy_A(buf_copy, tiled_mma).get_slice(ltid)
        thr_g2r_B = fx.make_tiled_copy_B(buf_copy, tiled_mma).get_slice(ltid)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        k_blocks16 = (tile_k * elem_bytes) // 16
        swz_bits = k_blocks16.bit_length() - (0 if M >= 1024 else 1)
        swz = fx.SwizzleType.get(swz_bits, 4, swz_bits)
        # On the large tiles, permute the 16-byte K chunks before the XOR.
        # This spreads both the cooperative stores and MFMA reads over all
        # 64 LDS banks while preserving contiguous 16-byte accesses.

        def _make_sA(arr):
            return fx.make_view(
                arr.ptr,
                fx.make_composed_layout(
                    fx.static(swz),
                    (
                        fx.make_layout((tile_m, (16, 2, 4)), (tile_k, (1, 64, 16)))
                        if M >= 1024
                        else fx.make_ordered_layout((tile_m, tile_k), (1, 0))
                    ),
                ),
            )

        if const_expr(KG > 1):
            sA_stages = [
                fx.make_view(
                    fx.add_offset(lds.a.ptr, (grp * 2 + st) * a_lds_elems),
                    fx.make_composed_layout(
                        fx.static(swz),
                        (
                            fx.make_layout((tile_m, (16, 2, 4)), (tile_k, (1, 64, 16)))
                            if M >= 1024
                            else fx.make_ordered_layout((tile_m, tile_k), (1, 0))
                        ),
                    ),
                )
                for st in range_constexpr(2)
            ]
        else:
            sA_stages = [_make_sA(lds.a0), _make_sA(lds.a1)]

        pA_g = thr_g2s.partition_S(tA)
        pA_s_stages = [thr_g2s.partition_D(s) for s in sA_stages]
        pA_s2r_stages = [thr_s2r.partition_S(s) for s in sA_stages]
        pB_g = thr_g2r_B.partition_S(tB)

        frag_copy_A = fx.make_fragment_like(pA_s_stages[0][None, None, None])
        frag_A = thr_mma.make_fragment_A(sA_stages[0])
        frag_B_single_layout = thr_mma.partition_B(tB).layout(None, None, None, 0)
        frag_B_stages = [
            fx.make_fragment_like(frag_B_single_layout, layout_elem.ir_type)
            for _ in range(B_DEPTH)
        ]
        frag_C = thr_mma.make_fragment_C(tC)
        frag_T = thr_mma.make_fragment_C(tC)
        frag_A_retile = thr_s2r.retile(frag_A)
        frag_B_retile_stages = [thr_g2r_B.retile(b) for b in frag_B_stages]
        if const_expr(split_k > 1):
            buf_copy_out = fx.make_copy_atom(fx.rocdl.BufferCopy32b(CPOL_COHERENT), Float32)
        else:
            buf_copy_out = fx.make_copy_atom(fx.rocdl.BufferCopy16b(0), BFloat16)
        thr_r2g_C = fx.make_tiled_copy_C(buf_copy_out, tiled_mma).get_slice(ltid)
        pC_g = thr_r2g_C.partition_S(tC)
        frag_C_out = fx.make_fragment_like(frag_C, out_elem_cls.ir_type)
        frag_C_retile = thr_r2g_C.retile(frag_C_out)
        if const_expr(RING):
            pB_g_hs = [thr_g2r_B.partition_S(t) for t in tB_hs]
            frag_B_h_layout = thr_mma.partition_B(tB_hs[0]).layout(None, None, None, 0)
            frag_B_stages = [
                [fx.make_fragment_like(frag_B_h_layout, layout_elem.ir_type) for _ in range(NH)]
                for _ in range(B_DEPTH)
            ]
            frag_B_retile_stages = [[thr_g2r_B.retile(b) for b in st] for st in frag_B_stages]
            frag_C_hs = [thr_mma.make_fragment_C(t) for t in tC_hs]
            frag_T = thr_mma.make_fragment_C(tC_hs[0])
            pC_g_hs = [thr_r2g_C.partition_S(t) for t in tC_hs]
            frag_C_out_h = fx.make_fragment_like(frag_C_hs[0], out_elem_cls.ir_type)
            frag_C_retile_h = thr_r2g_C.retile(frag_C_out_h)

        def issue_B(kt, stage):
            if const_expr(RING):
                for h in range_constexpr(NH):
                    fx.copy(buf_copy, pB_g_hs[h][None, None, None, kt], frag_B_retile_stages[stage][h])
            else:
                fx.copy(buf_copy, pB_g[None, None, None, kt], frag_B_retile_stages[stage])

        # ── scale operands ──
        bx_m = bid_x * tile_m
        by_n = bid_y * tile_n
        wave_id = gpu.thread_id("x") // 64
        lane_id = gpu.thread_id("x") % 64
        lane_div_16 = lane_id // 16
        sa_rsrc = _make_rsrc(arg_scale_a, M * sk * 4)
        sb_rsrc = _make_rsrc(arg_scale_b, (N // SCALE_BLK) * sk * 4)
        row_base = fx.Int32(bx_m) + fx.Int32(lane_div_16) * 4
        if const_expr(single_nb):
            sb_bases = [fx.Int32(by_n // SCALE_BLK) * sk]
        else:
            sb_bases = [
                ((fx.Int32(by_n) + (fx.Int32(wave_id) + ni * num_waves) * 16) // SCALE_BLK) * sk
                for ni in range_constexpr(num_acc_n)
            ]

        def load_scales(kt):
            sa = []
            for mi in range_constexpr(m_repeat):
                base = fx.Int32(kt) * M + row_base + mi * 16
                if const_expr(sa_vec4):
                    v = Vec(_load_f32(sa_rsrc, base, 4))
                    sa.append([v[ii] for ii in range_constexpr(4)])
                else:
                    sa.append([
                        fx.Float32(_load_f32(sa_rsrc, base + ii, 1))
                        for ii in range_constexpr(4)
                    ])
            sb = [fx.Float32(_load_f32(sb_rsrc, b + fx.Int32(kt), 1)) for b in sb_bases]
            return sa, sb

        # ── comb-in-LDS: comb[kt*tile_m + r] = Sa[bx_m + r, k_off + kt] * Sb[k_off + kt] ──
        lane_off4 = fx.Int32(lane_div_16) * 4

        def stage_comb_load():
            # Issued before the A/B prologue loads so the in-order vmcnt wait that
            # gates the comb multiply leaves the A/B loads outstanding.
            vals = []
            if const_expr(sa_vec4):
                n_q = comb_elems // 4
                r4_bits = (tile_m // 4).bit_length() - 1
                for i in range_constexpr(max(1, n_q // wg_threads)):
                    q = (fx.Int32(tid) + i * wg_threads) & (n_q - 1)
                    if const_expr(n_cblk == 1):
                        kt = q >> r4_bits
                        sb_off = sb_bases[0]
                    else:
                        kt = (q >> r4_bits) & (num_tiles - 1)
                        blk = q >> (r4_bits + num_tiles.bit_length() - 1)
                        sb_off = (fx.Int32(by_n // SCALE_BLK) + blk) * sk
                    r4 = q & (tile_m // 4 - 1)
                    sa = _load_f32(sa_rsrc, (k_off + kt) * M + fx.Int32(bx_m) + r4 * 4, 4)
                    sb = _load_f32(sb_rsrc, sb_off + k_off + kt, 1)
                    vals.append((q * 4, sa, sb))
            else:
                r_bits = tile_m.bit_length() - 1
                for i in range_constexpr(max(1, comb_elems // wg_threads)):
                    q = (fx.Int32(tid) + i * wg_threads) & (comb_elems - 1)
                    if const_expr(n_cblk == 1):
                        kt = q >> r_bits
                        sb_off = sb_bases[0]
                    else:
                        kt = (q >> r_bits) & (num_tiles - 1)
                        blk = q >> (r_bits + num_tiles.bit_length() - 1)
                        sb_off = (fx.Int32(by_n // SCALE_BLK) + blk) * sk
                    r = q & (tile_m - 1)
                    sa = _load_f32(sa_rsrc, (k_off + kt) * M + fx.Int32(bx_m) + r, 1)
                    sb = _load_f32(sb_rsrc, sb_off + k_off + kt, 1)
                    vals.append((q, sa, sb))
            return vals

        def stage_comb_store(vals):
            for off, sa, sb in vals:
                sbf = fx.Float32(sb)
                if const_expr(sa_vec4):
                    v = Vec(sa)
                    prod = Vec.from_elements([v[ii] * sbf for ii in range_constexpr(4)], Float32)
                else:
                    prod = Vec.from_elements([fx.Float32(sa) * sbf], Float32)
                fx.ptr_store(prod, fx.add_offset(lds.comb.ptr, off))

        lane_off4_g = lane_off4
        comb_kstride = tile_m
        if const_expr(KG > 1):
            if const_expr(KG_INTERLEAVE):
                lane_off4_g = lane_off4 + grp * tile_m
                comb_kstride = KG * tile_m
            else:
                lane_off4_g = lane_off4 + grp * (nt * tile_m)

        def read_comb(cur_k):
            base = fx.Int32(cur_k) * comb_kstride + lane_off4_g
            return [
                [
                    Vec(fx.ptr_load(
                        fx.add_offset(lds.comb.ptr, base + (blk * num_tiles * tile_m + mi * 16)),
                        T.vec(4, Float32.ir_type),
                    ))
                    for mi in range_constexpr(m_repeat)
                ]
                for blk in range_constexpr(n_cblk)
            ]

        def fold_comb(cvecs):
            elems = []
            for p in range_constexpr(acc_size):
                ni = p // (m_repeat * 4)
                mi = (p // 4) % m_repeat
                ii = p % 4
                blk = 0 if n_cblk == 1 else (ni * num_waves * 16) // SCALE_BLK
                elems.append(cvecs[blk][mi][ii])
            vty = T.vec(acc_size, Float32.ir_type)
            comb_vec = mlir_vector.from_elements(vty, [as_ir_value(e) for e in elems])
            t = as_ir_value(frag_T.load())
            c = as_ir_value(frag_C.load())
            frag_C.store(math_d.FmaOp(t, comb_vec, c).result)

        def read_comb_blk(cur_k, blk):
            base = fx.Int32(cur_k) * tile_m + lane_off4
            vals = []
            for mi in range_constexpr(m_repeat):
                vals.append(Vec(fx.ptr_load(
                    fx.add_offset(lds.comb.ptr, base + (blk * num_tiles * tile_m + mi * 16)),
                    T.vec(4, Float32.ir_type),
                )))
                # Preserve the scale-vector read order; other instruction
                # classes remain free to overlap these reads.
                rocdl.sched_barrier("valu|salu|mfma_wmma|all_vmem|ds_write")
            return vals

        def fold_half(fc, cv):
            elems = []
            for p in range_constexpr(acc_size_h):
                mi = (p // 4) % m_repeat
                ii = p % 4
                elems.append(cv[mi][ii])
            vty = T.vec(acc_size_h, Float32.ir_type)
            comb_vec = mlir_vector.from_elements(vty, [as_ir_value(e) for e in elems])
            t = as_ir_value(frag_T.load())
            c = as_ir_value(fc.load())
            fc.store(math_d.FmaOp(t, comb_vec, c).result)

        def apply_scales(sa, sb):
            # acc = fma(tmp, Sa[row] * Sb, acc): one vector FMA (v_pk_fma_f32)
            # instead of separate mul + add per element.
            comb = []
            for bi in range_constexpr(len(sb)):
                comb.append([[sa[mi][ii] * sb[bi] for ii in range_constexpr(4)]
                             for mi in range_constexpr(m_repeat)])
            elems = []
            for p in range_constexpr(acc_size):
                ni = p // (m_repeat * 4)
                mi = (p // 4) % m_repeat
                ii = p % 4
                bi = 0 if single_nb else ni
                elems.append(comb[bi][mi][ii])
            vty = T.vec(acc_size, Float32.ir_type)
            comb_vec = mlir_vector.from_elements(vty, [as_ir_value(e) for e in elems])
            t = as_ir_value(frag_T.load())
            c = as_ir_value(frag_C.load())
            frag_C.store(math_d.FmaOp(t, comb_vec, c).result)

        def build_scheduler(numer, denom):
            if const_expr(denom <= 0):
                return []
            if const_expr(numer <= 0):
                return [0] * denom
            out = []
            prev = 0
            for i in range_constexpr(denom):
                cur = ((i + 1) * numer + (denom - 1)) // denom
                out.append(cur - prev)
                prev = cur
            return out

        def hot_loop_scheduler():
            mfma_group = num_acc_n
            num_mfma_per_tile_k = tile_k // 128
            mfma_total = num_mfma_per_tile_k * m_repeat * mfma_group
            dswr_tail = num_a_loads
            dstr_advance = 2
            if const_expr(dswr_tail > mfma_total):
                dswr_tail = mfma_total
            dsrd_preload_eff = min(int(dsrd_preload), num_ds_load_sched)
            dvmem_preload_eff = min(int(dvmem_preload), num_gmem_loads)
            vmem_remaining = num_gmem_loads - dvmem_preload_eff
            dsrd_remaining = num_ds_load_sched - dsrd_preload_eff
            if const_expr(vmem_remaining > 0 and vmem_remaining < mfma_total):
                vmem_schedule = build_scheduler(vmem_remaining, vmem_remaining) + [0] * (
                    mfma_total - vmem_remaining
                )
            else:
                vmem_schedule = build_scheduler(vmem_remaining, mfma_total)
            dsrd_schedule = build_scheduler(dsrd_remaining, mfma_total)
            dswr_start = max(mfma_total - dswr_tail - dstr_advance, 0)
            last_dsrd_mfma_idx = -1
            for sched_idx in range_constexpr(mfma_total):
                if const_expr(dsrd_schedule[sched_idx]):
                    last_dsrd_mfma_idx = sched_idx
            dswr_start = max(dswr_start, last_dsrd_mfma_idx + 1)
            idx_ds_read = dsrd_preload_eff
            idx_gmem_load = dvmem_preload_eff
            idx_ds_write = 0
            if const_expr(dvmem_preload_eff):
                rocdl.sched_vmem(dvmem_preload_eff)
            if const_expr(dsrd_preload_eff):
                rocdl.sched_dsrd(dsrd_preload_eff)
            for mfma_idx in range_constexpr(mfma_total):
                if const_expr(not RING):
                    rocdl.sched_mfma(1)
                n_dsrd = dsrd_schedule[mfma_idx]
                if const_expr(n_dsrd and (idx_ds_read < num_ds_load_sched)):
                    if const_expr(idx_ds_read + n_dsrd > num_ds_load_sched):
                        n_dsrd = num_ds_load_sched - idx_ds_read
                    if const_expr(n_dsrd):
                        rocdl.sched_dsrd(n_dsrd)
                        idx_ds_read += n_dsrd
                if const_expr(RING):
                    rocdl.sched_mfma(1)
                n_vmem = vmem_schedule[mfma_idx]
                if const_expr(n_vmem and (idx_gmem_load < num_gmem_loads)):
                    if const_expr(idx_gmem_load + n_vmem > num_gmem_loads):
                        n_vmem = num_gmem_loads - idx_gmem_load
                    if const_expr(n_vmem):
                        rocdl.sched_vmem(n_vmem)
                        idx_gmem_load += n_vmem
                if const_expr((idx_ds_write < dswr_tail) and (mfma_idx >= dswr_start)):
                    rocdl.sched_dswr(1)
                    idx_ds_write += 1
            if const_expr(idx_ds_write < num_a_loads):
                rocdl.sched_dswr(num_a_loads - idx_ds_write)
            rocdl.sched_barrier(0)

        acc_zero = Vec.filled(acc_size, 0.0, Float32)
        acc_zero_h = Vec.filled(acc_size_h, 0.0, Float32) if RING else None

        def mma_tile(a_stage, cur_frag_B):
            frag_T.store(acc_zero)
            fx.copy(uni_copy, pA_s2r_stages[a_stage][None, None, 0], frag_A_retile[None, None, 0])
            fx.gemm(tiled_mma, frag_T, frag_A[None, None, 0], cur_frag_B[None, None, 0], frag_T)

        n_sa = m_repeat * 4
        n_sc = n_sa + len(sb_bases)
        frag_copy_A_stages = [frag_copy_A, fx.make_fragment_like(pA_s_stages[0][None, None, None])]

        def pack_scales(sa, sb):
            flat = [sa[mi][ii] for mi in range_constexpr(m_repeat) for ii in range_constexpr(4)] + list(sb)
            return Vec.from_elements(flat, Float32)

        def unpack_scales(v):
            v = Vec(v)
            sa = [[v[mi * 4 + ii] for ii in range_constexpr(4)] for mi in range_constexpr(m_repeat)]
            sb = [v[n_sa + bi] for bi in range_constexpr(len(sb_bases))]
            return sa, sb

        def gk(kt, d=0):
            # global k-tile index of this group's local tile kt (+ d)
            if const_expr(KG > 1 and KG_INTERLEAVE):
                if const_expr(kt is None):
                    return k_off_g
                return k_off_g + (kt + d) * KG
            if const_expr(kt is None):
                return k_off_g
            if const_expr(d == 0):
                return k_off_g + kt
            return k_off_g + kt + d

        def issue_A(kt, buf):
            fx.copy(buf_copy, pA_g[None, None, None, gk(kt)], frag_copy_A_stages[buf])

        def pipeline_2stage(read_stage, cur_k, sc_cur, has_next, has_next2, b_stage, has_nextB):
            # Step k: scales(k+1), B(k+1) (or B(k+2) after the MFMA when B_AHEAD2)
            # and A(k+2) are issued; the LDS write of A(k+1) consumes the register
            # buffer loaded in step k-1, so no consumer waits on its own step's loads.
            write_stage = read_stage ^ 1
            cur_frag_B = frag_B_stages[b_stage]
            sc_next = None
            cvecs = None
            if const_expr(has_next):
                if const_expr(not USE_COMB):
                    # Scales first: the loop-carried copy of sc_next then waits only on them.
                    sc_next = pack_scales(*load_scales(k_off + cur_k + 1))
                if const_expr(not B_AHEAD2):
                    issue_B(gk(cur_k, 1), b_stage ^ 1)
            if const_expr(has_next2):
                issue_A(cur_k + 2, read_stage)
            cv_last = None
            if const_expr(RING):
                fx.copy(uni_copy, pA_s2r_stages[read_stage][None, None, 0], frag_A_retile[None, None, 0])
                cv_early = read_comb_blk(cur_k, 0) if RING_HOIST else None
                for h in range_constexpr(NH):
                    frag_T.store(acc_zero_h)
                    fx.gemm(tiled_mma, frag_T, frag_A[None, None, 0], cur_frag_B[h][None, None, 0], frag_T)
                    cv = cv_early if (RING_HOIST and h == 0) else read_comb_blk(cur_k, h)
                    if const_expr(h < NH - 1):
                        fold_half(frag_C_hs[h], cv)
                    else:
                        cv_last = cv
            else:
                mma_tile(read_stage, cur_frag_B)
            if const_expr(USE_COMB and not RING):
                # After the MFMAs: the comb values feed only the fold, so the
                # preloaded DS-read slots go to the A reads the MFMAs wait on.
                cvecs = read_comb(cur_k)
            if const_expr(B_AHEAD2 and has_nextB):
                issue_B(gk(cur_k, B_DEPTH), b_stage)
            if const_expr(has_next):
                fx.copy(uni_copy, frag_copy_A_stages[write_stage], pA_s_stages[write_stage][None, None, None])
            hot_loop_scheduler()
            if const_expr(not USE_COMB):
                apply_scales(*unpack_scales(sc_cur))
            if const_expr(has_next):
                gpu.barrier()
            if const_expr(RING):
                fold_half(frag_C_hs[NH - 1], cv_last)
            elif const_expr(USE_COMB):
                # Register-only fold; the barrier guards only LDS, so it need
                # not sit in front of it.
                fold_comb(cvecs)
            return sc_next

        # ── Prologue ──
        sc0 = None
        comb_vals = None
        if const_expr(USE_COMB):
            comb_vals = stage_comb_load()
        else:
            sc0 = pack_scales(*load_scales(k_off))
        issue_A(fx.Int32(0), 0)
        issue_B(gk(None), 0)
        if const_expr(nt > 1):
            issue_A(fx.Int32(1), 1)
            if const_expr(B_AHEAD2):
                for bi in range_constexpr(1, B_DEPTH):
                    issue_B(gk(bi), bi)
        if const_expr(USE_COMB):
            stage_comb_store(comb_vals)
        if const_expr(RING):
            for h in range_constexpr(NH):
                frag_C_hs[h].store(acc_zero_h)
        else:
            frag_C.store(acc_zero)
        fx.copy(uni_copy, frag_copy_A_stages[0], pA_s_stages[0][None, None, None])
        gpu.barrier()
        rocdl.sched_barrier(0)

        # ── Main loop: 2 tiles / iteration ping-pong ──
        # In-loop steps need k + 2 < num_tiles (A) and, with B_AHEAD2,
        # k + B_DEPTH < num_tiles (B); the rest are peeled as constexpr tail steps.
        lookahead = B_DEPTH if B_AHEAD2 else 2
        loop_end = max(nt - lookahead, 0) // UNROLL
        tail = nt - loop_end * UNROLL
        sc_cur = sc0
        if const_expr(loop_end > 0):
            if const_expr(RING):
                for iv, state in range(0, loop_end, 1, init=[fc.load() for fc in frag_C_hs]):
                    for h in range_constexpr(NH):
                        frag_C_hs[h].store(state[h])
                    k_base = fx.Int32(iv * UNROLL)
                    for j in range_constexpr(UNROLL):
                        pipeline_2stage(j % 2, k_base + fx.Int32(j), None, True, True, j % B_DEPTH, True)
                    results = yield [fc.load() for fc in frag_C_hs]
                for h in range_constexpr(NH):
                    frag_C_hs[h].store(results[h])
            elif const_expr(USE_COMB):
                for iv, state in range(0, loop_end, 1, init=[frag_C.load()]):
                    frag_C.store(state[0])
                    k_base = fx.Int32(iv * UNROLL)
                    for j in range_constexpr(UNROLL):
                        pipeline_2stage(j % 2, k_base + fx.Int32(j), None, True, True, j % B_DEPTH, True)
                    results = yield [frag_C.load()]
                # a single iter_arg comes back as the bare value, not a list
                frag_C.store(results)
            else:
                for iv, state in range(0, loop_end, 1, init=[frag_C.load(), sc0]):
                    frag_C.store(state[0])
                    k_base = fx.Int32(iv * UNROLL)
                    scj = state[1]
                    for j in range_constexpr(UNROLL):
                        scj = pipeline_2stage(j % 2, k_base + fx.Int32(j), scj, True, True, j % B_DEPTH, True)
                    results = yield [frag_C.load(), scj]
                frag_C.store(results[0])
                sc_cur = results[1]
        k_tail0 = nt - tail
        for j in range_constexpr(tail):
            kt = k_tail0 + j
            sc_cur = pipeline_2stage(
                kt % 2, fx.Int32(kt), sc_cur, kt + 1 < nt, kt + 2 < nt,
                kt % B_DEPTH, kt + B_DEPTH < nt,
            )

        # ── cross-group reduce (kgroups > 1): every group ends with the full sum ──
        if const_expr(KG > 1):
            acc_g = Vec(frag_C.load())
            red_n = 256 * acc_size
            own_r = grp * red_n + ltid * 4
            for j in range_constexpr(acc_size // 4):
                v4 = Vec.from_elements([acc_g[4 * j + i] for i in range_constexpr(4)], Float32)
                fx.ptr_store(v4, fx.add_offset(lds.red.ptr, own_r + j * 1024))
            gpu.barrier()
            sums_g = [
                Vec.from_elements([acc_g[4 * j + i] for i in range_constexpr(4)], Float32)
                for j in range_constexpr(acc_size // 4)
            ]
            for d in range_constexpr(1, KG):
                peer_r = ((grp + d) & (KG - 1)) * red_n + ltid * 4
                for j in range_constexpr(acc_size // 4):
                    sums_g[j] = sums_g[j] + Vec(fx.ptr_load(
                        fx.add_offset(lds.red.ptr, peer_r + j * 1024), T.vec(4, Float32.ir_type)
                    ))
            frag_C.store(Vec.from_elements(
                [sums_g[p // 4][p % 4] for p in range_constexpr(acc_size)], Float32
            ))
            is_g0 = (grp == fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))

        # ── Epilogue ──
        if const_expr(split_k > 1):
            assert split_k & (split_k - 1) == 0  # peer index uses & (split_k - 1)
            # Fragment-native workspace: slot (plane s, tile, j) holds 1024 floats,
            # thread tid's frag_C[4j:4j+4] at tid*4 -> one coherent dwordx4 per j.
            n_vec = acc_size // 4
            gx_t = (M + tile_m - 1) // tile_m
            n_tiles = gx_t * (N // tile_n)
            slot_bytes = n_vec * 4096
            ws_rsrc = _make_rsrc(arg_c, split_k * n_tiles * slot_bytes)
            tile_lin = fx.Int32(bid_x) * (N // tile_n) + fx.Int32(bid_y)
            voff = fx.Int32(ltid) * 16
            aux = ir.IntegerAttr.get(T.i32, CPOL_COHERENT)
            acc = Vec(frag_C.load())
            own_base = (fx.Int32(bid_z) * n_tiles + tile_lin) * slot_bytes

            def ws_store():
                for j in range_constexpr(n_vec):
                    v4 = Vec.from_elements([acc[4 * j + i] for i in range_constexpr(4)], Float32)
                    rocdl_d.RawPtrBufferStoreOp(
                        _iv(v4), ws_rsrc, _iv(voff + j * 4096), _iv(own_base), aux=aux
                    )

            if const_expr(KG > 1):
                _gated(is_g0, ws_store)
            else:
                ws_store()
            rocdl.s_waitcnt(0)
            gpu.barrier()

            g_o = fx.rocdl.make_buffer_tensor(
                fx.Tensor(fx.make_view(fx.get_iter(arg_out), fx.make_layout((M_MAX, N), (N, 1)))),
                max_size=False, num_records_bytes=fx.Int64(M * N * 2),
            )
            t_o = fx.flat_divide(g_o, fx.make_tile(tile_m, tile_n))[None, None, bid_x, bid_y]
            o_atom = fx.make_copy_atom(fx.rocdl.BufferCopy16b(0), BFloat16)
            thr_r2g_o = fx.make_tiled_copy_C(o_atom, tiled_mma).get_slice(ltid)
            p_o = thr_r2g_o.partition_S(t_o)
            frag_o = fx.make_fragment_like(frag_C, BFloat16.ir_type)
            frag_o_retile = thr_r2g_o.retile(frag_o)
            v4ty = T.vec(4, Float32.ir_type)

            def finish():
                sums = [
                    Vec.from_elements([acc[4 * j + i] for i in range_constexpr(4)], Float32)
                    for j in range_constexpr(n_vec)
                ]
                for d in range_constexpr(1, split_k):
                    peer = (fx.Int32(bid_z) + d) & (split_k - 1)
                    pbase = (peer * n_tiles + tile_lin) * slot_bytes
                    for j in range_constexpr(n_vec):
                        ld = rocdl_d.RawPtrBufferLoadOp(
                            v4ty, ws_rsrc, _iv(voff + j * 4096), _iv(pbase), aux=aux
                        ).result
                        sums[j] = sums[j] + Vec(ld)
                flat = [sums[p // 4][p % 4] for p in range_constexpr(acc_size)]
                frag_o.store(Vec.from_elements(flat, Float32).to(BFloat16))
                fx.copy(o_atom, frag_o_retile, p_o)

            if const_expr(KG > 1):
                _splitk_frag_reduce_g(
                    arg_semaphore, lds.split_flag.ptr, tid, bid_x, bid_y, N // tile_n, split_k,
                    finish, is_g0,
                )
            else:
                _splitk_frag_reduce(
                    arg_semaphore, lds.split_flag.ptr, tid, bid_x, bid_y, N // tile_n, split_k, finish
                )
        elif const_expr(RING):
            for h in range_constexpr(NH):
                frag_C_out_h.store(Vec(frag_C_hs[h].load()).to(out_elem_cls))
                fx.copy(buf_copy_out, frag_C_retile_h, pC_g_hs[h])
        else:
            frag_C_out.store(Vec(frag_C.load()).to(out_elem_cls))
            if const_expr(KG > 1):
                def out_store():
                    fx.copy(buf_copy_out, frag_C_retile, pC_g)

                _gated(is_g0, out_store)
            else:
                fx.copy(buf_copy_out, frag_C_retile, pC_g)

    @flyc.jit
    def launch_gemm(
        arg_c: fx.Tensor,
        arg_out: fx.Tensor,
        arg_semaphore: fx.Tensor,
        arg_a: fx.Tensor,
        arg_b: fx.Tensor,
        arg_scale_a: fx.Tensor,
        arg_scale_b: fx.Tensor,
        i32_m: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        val_per_thr = a_load_bytes // elem_bytes
        thrs_k = tile_k // val_per_thr
        thrs_m = total_threads // thrs_k
        tiled_copy_g2s = fx.make_tiled_copy(
            fx.make_copy_atom(fx.UniversalCopy128b(), layout_elem),
            fx.make_layout(
                ((thrs_k, thrs_m), (1, val_per_thr)),
                ((thrs_m * val_per_thr, 1), (1, thrs_m)),
            ),
            fx.make_tile(thrs_m, tile_k),
        )

        kp_elems = 16
        n0 = N // 16
        k0 = K // 64
        s_nlane = kp_elems
        s_klane = 16 * s_nlane
        s_k0 = 4 * s_klane
        s_n0 = k0 * s_k0
        preshuffle_B = fx.Tensor(
            fx.make_view(
                fx.get_iter(arg_b),
                fx.make_layout(
                    ((16, n0), (kp_elems, 4, k0)), ((s_nlane, s_n0), (1, s_klane, s_k0))
                ),
            )
        )
        arg_a_2d = fx.Tensor(
            fx.make_view(fx.get_iter(arg_a), fx.make_layout((M_MAX, K), (K, 1)))
        )
        arg_c_2d = fx.Tensor(
            fx.make_view(fx.get_iter(arg_c), fx.make_layout((M_MAX, N), (N, 1)))
        )
        gx = (M + tile_m - 1) // tile_m
        gy = N // tile_n
        kernel_gemm(
            arg_c_2d,
            arg_out,
            arg_semaphore,
            arg_a_2d,
            preshuffle_B,
            arg_scale_a,
            arg_scale_b,
            i32_m,
            tiled_copy_g2s,
            value_attrs={"rocdl.waves_per_eu": waves_per_eu},
        ).launch(grid=(gx, gy, split_k), block=(wg_threads, 1, 1), stream=stream)

    return launch_gemm


# ── skinny path (small M): no split-K ─────────────────────────────────────────
# Grid (1, N/16): each WG owns one 16-column B block for the full K.  Its 4 waves
# each take a contiguous quarter of K (16 k-tiles) with a single-wave MFMA.
# B uses a register ring. For M>=2, A goes directly to a wave-private LDS ring;
# M=1 retains direct register loads. The four partial tiles are summed in LDS.
# No workspace, semaphore or
# atomics, so the split-K tail (coherent partial stores -> atomic -> peer loads,
# ~3 us at M<=16) disappears.
SKINNY_MAX_M = 32
SKINNY_DEPTH = {16: 6, 32: 5, 64: 4}
SKINNY_LDS_A_MIN_M = 2
# waves per WG for the skinny path, keyed by M (default 4).  nw=8 measured
# slower at every M (M=32: 8.0 vs 7.3 us kernel, M=16: 5.4 vs 5.1 us).
SKINNY_NW = {}
# M values whose scale_a LDS staging store is placed after the prologue ring
# issue (otherwise right after its load): M=1 3.82 vs 3.99 us; M=32 is 0.5 us
# slower late; M=2..16 neutral.
SKINNY_SA_LATE = {1, 8, 16, 32}


@functools.lru_cache(maxsize=16)
def _compile_skinny(M, tile_m, n_sub=1, nw=4, lds_a=False):
    N = N_CONST
    K = K_CONST
    tile_n = 16 * n_sub
    tile_k = 128
    layout_elem = Float8E4M3FN
    kt_per_wave = K // tile_k // nw
    depth = min(SKINNY_DEPTH.get(tile_m, 4) if lds_a else 8, kt_per_wave)
    m_repeat = tile_m // 16
    acc_size = m_repeat * n_sub * 4
    sa_vec4 = (M % 4) == 0
    sk = K // SCALE_BLK
    # Per-wave scale_a chunk (its kt_per_wave k-tiles x all M rows) is staged
    # once into LDS with sa_nld coalesced vec4 loads; per k-tile reads hit LDS.
    sa_nld = (kt_per_wave * M + 255) // 256
    sa_wave = sa_nld * 256 + tile_m
    sa_late = M in SKINNY_SA_LATE

    @fx.struct
    class SharedStorage:
        red: fx.Array[Float32, nw * 64 * acc_size, 16]
        if M > 4:
            sa: fx.Array[Float32, nw * sa_wave, 16]
        if lds_a:
            a: fx.Array[layout_elem, nw * depth * tile_m * tile_k, 16]

    @flyc.kernel
    def kernel_skinny(
        arg_out: fx.Tensor,
        arg_a: fx.Tensor,
        arg_b: fx.Tensor,
        arg_scale_a: fx.Tensor,
        arg_scale_b: fx.Tensor,
        i32_m: fx.Int32,
        tiled_copy_g2s: fx.TiledCopy,
    ):
        tid = fx.thread_idx.x
        bid_x, bid_y, _bz = fx.block_idx
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        wave_id = gpu.thread_id("x") // 64
        lane_id = gpu.thread_id("x") % 64
        lane = fx.Int32(tid) & 63
        wave_u = rocdl_d.ReadfirstlaneOp(T.i32, _iv(fx.Int32(tid) >> 6)).result
        kbase = fx.Int32(wave_u) * kt_per_wave

        _scale_atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, layout_elem))
        tiled_mma = fx.make_tiled_mma(
            _scale_atom,
            fx.make_layout((1, 1, 1), (0, 0, 0)),
            fx.make_tile(None, None, fx.make_layout((32, 4), (1, 32))),
        )
        gA = fx.rocdl.make_buffer_tensor(arg_a, max_size=False, num_records_bytes=fx.Int64(M * K))
        gB = fx.rocdl.make_buffer_tensor(arg_b)
        gC = fx.rocdl.make_buffer_tensor(arg_out, max_size=False, num_records_bytes=fx.Int64(M * N * 2))
        tA = fx.flat_divide(gA, fx.make_tile(tile_m, tile_k))[None, None, bid_x, None]
        tB = fx.flat_divide(gB, fx.make_tile(tile_n, tile_k))[None, None, bid_y, None]
        tC = fx.flat_divide(gC, fx.make_tile(tile_m, tile_n))[None, None, bid_x, bid_y]

        buf_copy = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), layout_elem)
        thr_mma = tiled_mma.thr_slice(lane)
        thr_g2r_A = fx.make_tiled_copy_A(buf_copy, tiled_mma).get_slice(lane)
        thr_g2r_B = fx.make_tiled_copy_B(buf_copy, tiled_mma).get_slice(lane)
        pA_g = thr_g2r_A.partition_S(tA)
        pB_g = thr_g2r_B.partition_S(tB)
        fA_layout = thr_mma.partition_A(tA).layout(None, None, None, 0)
        fB_layout = thr_mma.partition_B(tB).layout(None, None, None, 0)
        fA = [fx.make_fragment_like(fA_layout, layout_elem.ir_type) for _ in range(depth)]
        fB = [fx.make_fragment_like(fB_layout, layout_elem.ir_type) for _ in range(depth)]
        fA_r = [thr_g2r_A.retile(f) for f in fA]
        if const_expr(lds_a):
            # Each wave owns a complete LDS ring. Async DMA writes directly to
            # the same swizzled layout consumed by the MFMA operand reads.
            swz = fx.SwizzleType.get(3, 4, 3)
            sA = [
                fx.make_view(
                    fx.add_offset(lds.a.ptr, (fx.Int32(wave_u) * depth + st) * (tile_m * tile_k)),
                    fx.make_composed_layout(
                        fx.static(swz), fx.make_ordered_layout((tile_m, tile_k), (1, 0))
                    ),
                )
                for st in range_constexpr(depth)
            ]
            a_rsrc = _make_rsrc(arg_a, M * K)
            thr_s2r = fx.make_tiled_copy_A(buf_copy, tiled_mma).get_slice(lane)
            pA_s2r = [thr_s2r.partition_S(v) for v in sA]
            frag_A1 = thr_mma.make_fragment_A(sA[0])
            frag_A1_r = thr_s2r.retile(frag_A1)
            uni_copy = fx.make_copy_atom(fx.UniversalCopy128b(), layout_elem)
        fB_r = [thr_g2r_B.retile(f) for f in fB]
        if const_expr(lds_a):
            fB_current = fx.make_fragment_like(fB_layout, layout_elem.ir_type)
        frag_C = thr_mma.make_fragment_C(tC)
        frag_T = thr_mma.make_fragment_C(tC)

        lane_div_16 = lane_id // 16
        sa_rsrc = _make_rsrc(arg_scale_a, M * sk * 4)
        sb_rsrc = _make_rsrc(arg_scale_b, (N // SCALE_BLK) * sk * 4)
        row_base = fx.Int32(bid_x) * tile_m + fx.Int32(lane_div_16) * 4
        sb_base = (fx.Int32(bid_y) * tile_n // SCALE_BLK) * sk

        # One-shot scale preload: scale_a chunk -> wave-private LDS (same-wave
        # LDS ops are ordered, no barrier), scale_b: lane j holds k-tile kbase+j.
        sa_lds = fx.Int32(wave_u) * sa_wave
        # Each wave's complete M<=4 scale slice fits across its 64 lanes.
        # Form the FP32 products once and broadcast the current rows with readlane.
        if const_expr(M <= 4):
            scale_q = lane % (kt_per_wave * M)
            sa_reg = fx.Float32(_load_f32(sa_rsrc, kbase * M + scale_q, 1))
            sb_reg = fx.Float32(_load_f32(sb_rsrc, sb_base + kbase + scale_q // M, 1))
            comb_reg = _iv(sa_reg * sb_reg)
        else:
            sa_pre = [Vec(_load_f32(sa_rsrc, kbase * M + j * 256 + lane * 4, 4)) for j in range_constexpr(sa_nld)]

        def store_sa():
            if const_expr(M > 4):
                for j in range_constexpr(sa_nld):
                    fx.ptr_store(sa_pre[j], fx.add_offset(lds.sa.ptr, sa_lds + j * 256 + lane * 4))

        if const_expr(not sa_late):
            store_sa()

        if const_expr(M > 4):
            sb_v = _load_f32(sb_rsrc, sb_base + kbase + (lane % kt_per_wave), 1)

        def load_scales(i):
            if const_expr(M <= 4):
                vals = [
                    fx.Float32(rocdl_d.ReadlaneOp(T.f32, comb_reg, _iv(fx.Int32(i * M + ii))).result)
                    for ii in range_constexpr(M)
                ]
                return [[vals[ii % M] for ii in range_constexpr(4)]], fx.Float32(1.0)
            else:
                sa = []
                for mi in range_constexpr(m_repeat):
                    base = sa_lds + i * M + row_base + mi * 16
                    if const_expr(sa_vec4):
                        v = Vec(fx.ptr_load(fx.add_offset(lds.sa.ptr, base), T.vec(4, Float32.ir_type)))
                        sa.append([v[ii] for ii in range_constexpr(4)])
                    else:
                        sa.append([
                            fx.Float32(fx.ptr_load(fx.add_offset(lds.sa.ptr, base + ii), Float32.ir_type))
                            for ii in range_constexpr(4)
                        ])
                sb = fx.Float32(rocdl_d.ReadlaneOp(T.f32, sb_v, _iv(fx.Int32(i))).result)
                return sa, sb

        def apply_scales(sa, sb):
            elems = [sa[(p // 4) % m_repeat][p % 4] * sb for p in range_constexpr(acc_size)]
            comb_vec = mlir_vector.from_elements(
                T.vec(acc_size, Float32.ir_type), [as_ir_value(e) for e in elems]
            )
            t = as_ir_value(frag_T.load())
            c = as_ir_value(frag_C.load())
            frag_C.store(math_d.FmaOp(t, comb_vec, c).result)

        def issue_B(i, s):
            fx.copy(buf_copy, pB_g[None, None, None, kbase + i], fB_r[s])

        def issue_A(i, s):
            kt = kbase + i
            if const_expr(lds_a):
                for j in range_constexpr(tile_m * tile_k // 1024):
                    physical = lane * 16 + j * 1024
                    # Swizzle<3,4,3> is self-inverse on each 1 KiB chunk.
                    logical = physical ^ ((physical >> 3) & 112)
                    row = fx.Int32(bid_x) * tile_m + logical // tile_k
                    offset = row * K + kt * tile_k + logical % tile_k
                    lds_offset = (fx.Int32(wave_u) * depth + s) * (tile_m * tile_k) + j * 1024
                    dst_addr = fx.Int32(fx.ptrtoint(fx.add_offset(lds.a.ptr, lds_offset)))
                    dst = llvm_d.IntToPtrOp(llvm_d.PointerType.get(address_space=3), _iv(dst_addr)).result
                    rocdl_d.RawPtrBufferLoadAsyncLdsOp(
                        a_rsrc, dst, _i32c(16), _iv(offset), _i32c(0), _i32c(0)
                    )
                rocdl.asyncmark()
            else:
                fx.copy(buf_copy, pA_g[None, None, None, kt], fA_r[s])

        acc_zero = Vec.filled(acc_size, 0.0, Float32)
        for i in range_constexpr(depth):
            issue_B(i, i)
            issue_A(i, i)
        # stored after the ring is in flight: the vmcnt wait only covers sa_pre.
        if const_expr(sa_late):
            store_sa()
        frag_C.store(acc_zero)
        for i in range_constexpr(kt_per_wave):
            s = i % depth
            sc = load_scales(i)
            frag_T.store(acc_zero)
            if const_expr(lds_a):
                # Preserve the current B operand before reusing its ring slot.
                # B can refill while the current A tile is still in flight.
                fB_current.store(fB[s].load())
                if const_expr(i + depth < kt_per_wave):
                    issue_B(i + depth, s)
                    rocdl.sched_barrier(0)
                rocdl.wait_asyncmark(min(depth - 1, kt_per_wave - i - 1))
                fx.copy(uni_copy, pA_s2r[s][None, None, 0], frag_A1_r[None, None, 0])
                fx.gemm(tiled_mma, frag_T, frag_A1[None, None, 0], fB_current[None, None, 0], frag_T)
            else:
                fx.gemm(tiled_mma, frag_T, fA[s][None, None, 0], fB[s][None, None, 0], frag_T)
            if const_expr(not lds_a):
                apply_scales(*sc)
            if const_expr(i + depth < kt_per_wave):
                if const_expr(lds_a):
                    # A's LDS reads are complete before the slot is recycled.
                    # The refill can overlap the MFMA result and scale fold.
                    rocdl.sched_barrier(0)
                else:
                    issue_B(i + depth, s)
                issue_A(i + depth, s)
            if const_expr(lds_a):
                apply_scales(*sc)

        # ── cross-wave reduce through LDS ──
        acc = Vec(frag_C.load())
        own = (fx.Int32(wave_id) * 64 + fx.Int32(lane_id)) * acc_size
        fx.ptr_store(acc, fx.add_offset(lds.red.ptr, own))
        gpu.barrier()
        vty = T.vec(acc_size, Float32.ir_type)
        tot = None
        for w in range_constexpr(nw):
            v = Vec(fx.ptr_load(
                fx.add_offset(lds.red.ptr, (fx.Int32(lane_id) + w * 64) * acc_size), vty
            ))
            tot = v if tot is None else tot + v
        o_atom = fx.make_copy_atom(fx.rocdl.BufferCopy16b(0), BFloat16)
        thr_r2g = fx.make_tiled_copy_C(o_atom, tiled_mma).get_slice(lane)
        p_o = thr_r2g.partition_S(tC)
        frag_o = fx.make_fragment_like(frag_C, BFloat16.ir_type)
        frag_o.store(tot.to(BFloat16))
        fx.copy(o_atom, thr_r2g.retile(frag_o), p_o)

    @flyc.jit
    def launch_skinny(
        arg_out: fx.Tensor,
        arg_a: fx.Tensor,
        arg_b: fx.Tensor,
        arg_scale_a: fx.Tensor,
        arg_scale_b: fx.Tensor,
        i32_m: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        kp_elems = 16
        n0 = N // 16
        k0 = K // 64
        s_nlane = kp_elems
        s_klane = 16 * s_nlane
        s_k0 = 4 * s_klane
        s_n0 = k0 * s_k0
        preshuffle_B = fx.Tensor(
            fx.make_view(
                fx.get_iter(arg_b),
                fx.make_layout(
                    ((16, n0), (kp_elems, 4, k0)), ((s_nlane, s_n0), (1, s_klane, s_k0))
                ),
            )
        )
        arg_a_2d = fx.Tensor(fx.make_view(fx.get_iter(arg_a), fx.make_layout((M_MAX, K), (K, 1))))
        arg_o_2d = fx.Tensor(fx.make_view(fx.get_iter(arg_out), fx.make_layout((M_MAX, N), (N, 1))))
        thrs_k = tile_k // 16
        thrs_m = 64 // thrs_k
        tiled_copy_g2s = fx.make_tiled_copy(
            fx.make_copy_atom(fx.UniversalCopy128b(), layout_elem),
            fx.make_layout(((thrs_k, thrs_m), (1, 16)), ((thrs_m * 16, 1), (1, thrs_m))),
            fx.make_tile(thrs_m, tile_k),
        )
        kernel_skinny(
            arg_o_2d, arg_a_2d, preshuffle_B, arg_scale_a, arg_scale_b, i32_m, tiled_copy_g2s,
        ).launch(grid=((M + tile_m - 1) // tile_m, N // tile_n, 1), block=(nw * 64, 1, 1), stream=stream)

    return launch_skinny


def _make_skinny_launch(m):
    tile_m = max(16, 1 << (m - 1).bit_length())
    exe = _compile_skinny(m, tile_m, 1, SKINNY_NW.get(m, 4), m >= SKINNY_LDS_A_MIN_M)
    state = {}

    def launch(a, b, a_scale, b_scale, out):
        args = (
            out.view(-1),
            a.view(torch.int8).view(-1),
            b.view(torch.int8).view(-1),
            a_scale.view(-1),
            b_scale.view(-1),
            m,
            fx.Stream(torch.cuda.current_stream()),
        )
        cf = state.get("cf")
        if cf is None:
            cf = flyc.compile(exe, *args)
            state["cf"] = cf
        if not _dispatch_mode(state, exe, args):
            cf(*args)

    return launch


def _make_launch(m, n, k, sn, sk):
    if n != N_CONST or k != K_CONST or sn != N_CONST // SCALE_BLK or sk != K_CONST // SCALE_BLK:
        raise ValueError("unsupported shape")
    if m <= SKINNY_MAX_M:
        return _make_skinny_launch(m)
    tile_m, tile_n, split_k, kgroups = _pick_tiles(m)
    wpe = _WAVES_PER_EU.get((tile_m, tile_n, split_k)) if kgroups == 1 else None
    exe = _compile(m, tile_m, tile_n, split_k, wpe, kgroups)
    state = {}
    dev = torch.device("cuda", torch.cuda.current_device())
    if split_k > 1:
        # padded to whole tiles: the fragment-native slots cover tile_m rows.
        workspace = torch.empty(split_k * ((m + tile_m - 1) // tile_m) * tile_m * n, dtype=torch.float32, device=dev)
        semaphore = torch.zeros(((m + tile_m - 1) // tile_m) * (n // tile_n), dtype=torch.int32, device=dev)
    else:
        workspace = None
        semaphore = torch.empty(0, dtype=torch.int32, device=dev)

    def launch(a, b, a_scale, b_scale, out):
        args = (
            out.view(-1) if workspace is None else workspace,
            out.view(-1),
            semaphore,
            a.view(torch.int8).view(-1),
            b.view(torch.int8).view(-1),
            a_scale.view(-1),
            b_scale.view(-1),
            m,
            fx.Stream(torch.cuda.current_stream()),
        )
        cf = state.get("cf")
        if cf is None:
            cf = flyc.compile(exe, *args)
            state["cf"] = cf
        if not _dispatch_mode(state, exe, args):
            cf(*args)

    return launch


def build_gemm_a8w8_blockwise_scaled_blk128x128_nt_obfloat16_bshuf16x16_asraw_n4096_k8192_module(
    *, m, n=4096, k=8192, sn=32, sk=64
):
    return _make_launch(m, n, k, sn, sk)


def build_gemm_a8w8_blockwise_scaled_blk128x128_nt_25bd7a_module(*, m, n=4096, k=8192, sn=32, sk=64):
    return _make_launch(m, n, k, sn, sk)

# ---------------------------------------------------------------------------
# AKLR workload-schema entry point.
#
# The builder above compiles for one set of axes, so built launches are cached
# by the axes they were built for: calling the builder per invocation would
# recompile every time. The first call for a new shape therefore includes
# compilation. The builder keeps its name and is still the symbol the Arena
# harness scores, so this entry point is purely additive.
# ---------------------------------------------------------------------------

import functools as _aklr_functools

_AKLR_INPUTS = ['a', 'b', 'a_scale', 'b_scale']
_AKLR_SHAPES = {'a': ['m', 'k'], 'b': ['n', 'k'], 'a_scale': ['m', 'sk'], 'b_scale': ['sn', 'sk']}
_AKLR_CONST_AXES = {'n': 4096, 'k': 8192, 'sn': 32, 'sk': 64}


@_aklr_functools.lru_cache(maxsize=None)
def _aklr_launch(axes):
    return build_gemm_a8w8_blockwise_scaled_blk128x128_nt_obfloat16_bshuf16x16_asraw_n4096_k8192_module(**dict(axes))


def run(*, a, b, a_scale, b_scale, scale_major_mode, trans_b, operand_format, bias, out_dtype, out):
    """Compute gemm_a8w8_blockwise_scaled_blk128x128_nt_obfloat16_bshuf16x16_asraw_n4096_k8192 into ``out``.

    Writes the result into ``out``. The attrs, ``bias`` and ``out_dtype`` are
    fixed by this schema's dispatch point and ignored.
    """
    values = {'a': a, 'b': b, 'a_scale': a_scale, 'b_scale': b_scale}
    axes = dict(_AKLR_CONST_AXES)
    for name, shape in _AKLR_SHAPES.items():
        for dim, size in zip(shape, values[name].shape):
            if isinstance(dim, str):
                axes[dim] = int(size)
    _aklr_launch(tuple(sorted(axes.items())))(*(values[name] for name in _AKLR_INPUTS), out)


# ---- launch-path arms (kbcheck order flydsl__gemm__41_autotune_6_the_launch_path) ----
# LAUNCH_MODE picks how a call after the first reaches the kernel:
#   compiled      the CompiledFunction flyc.compile returned (as delivered)
#   jit           the @flyc.jit function, through AKLR's launch cache (bind + key + dict lookup)
#   jit_raw       FlyDSL 0.5's own JitFunction.__call__ (traces, lowers and keys every call)
#   static        a CompiledFunction built on flyc.from_torch_tensor wrappers, wrapped again every call
#   static_once   the same object, called with wrappers made once (valid only for the same tensors every call)
LAUNCH_MODE = "compiled"


def _raw_jit_call(exe, *args):
    from flydsl.compiler.jit_function import JitFunction

    call = getattr(JitFunction.__call__, "__wrapped__", JitFunction.__call__)
    return call(exe, *args)


def _static_args(args):
    return tuple(flyc.from_torch_tensor(v) if isinstance(v, torch.Tensor) else v for v in args)


def _dispatch_mode(state, exe, args):
    """Launch through LAUNCH_MODE; False when the mode is 'compiled' (the caller's own path)."""
    if LAUNCH_MODE == "jit":
        exe(*args)
    elif LAUNCH_MODE == "jit_raw":
        _raw_jit_call(exe, *args)
    elif LAUNCH_MODE == "static_raw":
        if "static_r" not in state:
            state["static_r"] = flyc.compile(exe, *_static_args(args))
            return True
        state["static_r"](*args)
    elif LAUNCH_MODE in ("static", "static_once"):
        if "static" not in state:
            wrapped = _static_args(args)
            state["static"] = flyc.compile(exe, *wrapped)
            state["static_args"] = wrapped
            return True
        if LAUNCH_MODE == "static_once":
            # wrappers kept per set of buffers: made again only when a data pointer changes
            key = tuple(v.data_ptr() if isinstance(v, torch.Tensor) else id(v) for v in args[:-1])
            if state.get("static_key") != key:
                state["static_key"], state["static_args"] = key, _static_args(args)
            wrapped = state["static_args"]
        else:
            wrapped = _static_args(args)
        state["static"](*wrapped)
    else:
        return False
    return True


def _entry(mode):
    def entry(**kwargs):
        global LAUNCH_MODE
        LAUNCH_MODE = mode
        try:
            return run(**kwargs)
        finally:
            LAUNCH_MODE = "compiled"
    return entry


run_jit = _entry("jit")
run_jit_raw = _entry("jit_raw")
run_static = _entry("static")
run_static_once = _entry("static_once")
run_static_raw = _entry("static_raw")
