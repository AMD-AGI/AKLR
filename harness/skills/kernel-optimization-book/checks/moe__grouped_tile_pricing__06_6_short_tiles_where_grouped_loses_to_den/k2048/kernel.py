"""Variant for the check of grouped_tile_pricing.md §6: the delivered n4096 k4096 fp8 blockwise kernel
(78e6bbcadf087b68) at K = 2048, one fixed large-M structure (128x128 tile, 4x4 wave tiles, NBUF 2, SCHED 1)."""
"""FlyDSL block-scaled FP8 GEMM (gfx950), AITER 16x16 preshuffled weights.

out[m, n] = sum_kb  S_a[m, kb] * S_b[n // 128, kb] * sum_{k in kb} A[m, k] * W[n, k]

Design
------
* The MFMA is issued transposed: the MFMA "A" operand is the (preshuffled)
  weight tile (16 n-rows), the MFMA "B" operand is the activation tile
  (16 m-cols).  The accumulator lane layout is then D[n=(l//16)*4+i][m=l%16],
  so each lane stores 4 consecutive bf16 of one output row (8-byte stores).
* One v_mfma_scale_f32_16x16x128_f8f6f4 (unit scales) covers one full
  128-wide K scale block.  Each lane owns 32 contiguous K values
  (k = kb*128 + (l//16)*32 + 0..31) for both operands; the preshuffled weight
  layout gives exactly that as two 16-byte loads.
* Block scaling is applied per K block on the fp32 partial product:
  acc += partial * (S_a[m, kb] * S_b[nb, kb]).
* Split-K across waves of one workgroup (KS waves) with an LDS reduction, so
  that small-M shapes still put enough waves on the GPU.
"""

import functools

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import fastmath as _fastmath

_N = 4096
_K = 2048
_BK = 128


def _buf_view(t, elem, n_units, unit_elems, nbytes):
    """Buffer-resource view of tensor ``t`` as (n_units, unit_elems)."""
    ptr = fx.get_iter(t)
    layout = fx.make_layout((n_units, unit_elems), (unit_elems, 1))
    view = fx.make_view(ptr, layout)
    return fx.rocdl.make_buffer_tensor(view, max_size=False, num_records_bytes=nbytes)


def _pick_config(m):
    # (TM, TN, WM, WN, KS)
    # Measured (back-to-back, MI355X): heavy in-workgroup split-K for small M
    # (memory/latency bound), 64x128 wave tiles for large M.
    if m in (4, 8, 16):
        # Eight K blocks per wave, with weight scales fetched in two batches.
        return (1, 1, 1, 1, 4)
    if m <= 16:
        # One 16-wide N tile per workgroup: 256 WGs fill the 256 CUs (TN=2
        # left half idle).  Kernel us, NEW loop, warm graph replay:
        #   m=1 3.47 -> 2.99, m=8 4.13 -> 3.60, m=16 4.77 -> 4.27
        #   (KS=4 within 0.05; KS=16 +0.15; at m=32 TN=1 / TM=2 lose 1.3-1.9).
        return (1, 1, 1, 1, 8)
    if m <= 32:
        return (1, 2, 1, 1, 4)
    if m <= 64:
        return (1, 4, 1, 1, 8)  # with _small_opts NEW path
    if m <= 128:
        # NEW path, KS=4: kernel 12.4 -> 11.3 us cold, 8.9 -> 8.0 us per call
        # (vs (2,4,1,1,8) old loop; KS=8 NEW 11.4/8.3, (1,4,..,8) 16.7/9.9).
        return (2, 4, 1, 1, 4)
    if m <= 256:
        return (4, 4, 1, 1, 8)
    if m <= 512:
        return (4, 8, 1, 1, 4)
    if m <= 1024:
        return (4, 8, 1, 1, 2)
    return (4, 8, 2, 1, 1)


def _small_opts(M):
    """(NEW, PF, LAG, RED) K-loop/epilogue options of _compile; on only for
    M <= 128, so every larger M compiles the original code path.

    NEW: restructured K loop (scales-first loads, hoisted scale, FMA scaling
    retired LAG MFMA tiles behind issue).  PF: K-block prefetch depth.
    RED: split-K reduction spread over the KS waves instead of wave 0.
    """
    # Retuned with batched scale loads and each shape's split-K wave count.
    # M=4 uses deeper prefetch; M=16 retires each scaled MFMA immediately.
    if M == 1:
        return (1, 2, 0, 1)
    if M == 4:
        return (1, 2, 2, 1)
    if M == 16:
        return (1, 1, 0, 1)
    if M == 8:
        return (1, 1, 4, 1)
    if M <= 16:
        return (1, 1, 3, 1)
    if M <= 128:
        return (1, 1, 2, 1)
    return (0, 0, 0, 0)


def _drain(fifo, acc, keep):
    """Retire queued (idx, part, scale) MFMA results until `keep` remain."""
    for _ in range(max(0, len(fifo) - keep)):
        pi, pp, ps = fifo.pop(0)
        acc[pi] = Vec(fx.fma(pp, ps, acc[pi]))


@functools.lru_cache(maxsize=None)
def _compile(M, TM, TN, WM, WN, KS):
    PREFETCH_RED = M <= 4
    N, K = _N, _K
    C_STRIDE = N
    KB = K // _BK
    assert KB % KS == 0
    KB_PER = KB // KS
    NEW, PF, LAG, RED = _small_opts(M)
    BM = WM * TM * 16
    BN = WN * TN * 16
    assert (TN * 16) <= 128 and 128 % (TN * 16) == 0
    n_waves = WM * WN * KS
    threads = 64 * n_waves
    grid_n = N // BN
    grid_m = (M + BM - 1) // BM
    grid = grid_n * grid_m

    a_bytes = M * K
    b_bytes = N * K
    c_bytes = M * C_STRIDE * 2
    sa_bytes = M * KB * 4
    sb_bytes = (N // 128) * KB * 4

    # LDS for split-K reduction: (KS-1) waves * TM*TN tiles * 64 lanes * 4 f32
    red_elems = max(1, (KS - 1) * WM * WN * TM * TN * 64 * 4)

    @fx.struct
    class SharedStorage:
        red: fx.Array[fx.Float32, red_elems, 16]

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def gemm_kernel(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        SA: fx.Tensor,
        SB: fx.Tensor,
    ):
        tid = fx.thread_idx.x.to(fx.Uint32)
        lane = tid % 64
        wave = tid // 64
        wk = wave % KS
        wmn = wave // KS
        wn = wmn % WN
        wm = wmn // WN
        bid = fx.block_idx.x.to(fx.Uint32)
        bn = bid % grid_n
        bm = bid // grid_n

        m0 = bm * BM + wm * (TM * 16)
        n0 = bn * BN + wn * (TN * 16)

        gA = _buf_view(A, fx.Int32, a_bytes // 16, 4, a_bytes)
        gB = _buf_view(B, fx.Int32, b_bytes // 16, 4, b_bytes)
        gC = _buf_view(C, fx.Int32, c_bytes // 8, 2, c_bytes)
        gSA = _buf_view(SA, fx.Float32, M * KB, 1, sa_bytes)
        gSB = _buf_view(SB, fx.Float32, (N // 128) * KB, 1, sb_bytes)

        ld16 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int32)
        ld4 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        st8 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.Int32)

        mma_atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, fx.Float8E4M3FN))

        r_i4 = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
        r_f1 = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float32)
        r_i2 = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)

        def load16(view, unit):
            fx.copy(ld16, fx.slice(view, (fx.Int32(unit), None)), r_i4)
            return Vec(fx.memref_load_vec(r_i4))

        def loadf(view, idx):
            fx.copy(ld4, fx.slice(view, (fx.Int32(idx), None)), r_f1)
            return Vec(fx.memref_load_vec(r_f1))[0]

        g = lane // 16
        l16 = lane % 16

        zero4 = Vec.filled(4, 0.0, fx.Float32)
        acc = [zero4] * (TM * TN)

        a_frag_t = fx.make_rmem_tensor(8, fx.Int32)
        b_frag_t = fx.make_rmem_tensor(8, fx.Int32)
        c_frag_t = fx.make_rmem_tensor(4, fx.Float32)

        nb = n0 // 128
        if const_expr(NEW and KB_PER in (4, 8) and M <= 16):
            # Fetch adjacent weight scales four at a time; a four-way split
            # consumes two batches and an eight-way split consumes one.
            gSB4 = _buf_view(SB, fx.Float32, (N // 128) * KB // 4, 4, sb_bytes)
            ld_s4 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float32)
            r_s4 = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32)
            sb_quads = []
            for q in range_constexpr(KB_PER // 4):
                fx.copy(ld_s4, fx.slice(gSB4, (fx.Int32((nb * KB + wk * KB_PER) // 4 + q), None)), r_s4)
                sb_quads.append(Vec(fx.memref_load_vec(r_s4)))
            # Only row zero is stored for M=1; its four scales are contiguous.
            if const_expr(M == 1):
                gSA4 = _buf_view(SA, fx.Float32, KB // 4, 4, sa_bytes)
                sa_quads = []
                for q in range_constexpr(KB_PER // 4):
                    fx.copy(ld_s4, fx.slice(gSA4, (fx.Int32(wk * (KB_PER // 4) + q), None)), r_s4)
                    sa_quads.append(Vec(fx.memref_load_vec(r_s4)))

        def load_block(kk):
            kb = wk * KB_PER + kk
            if const_expr(KB_PER in (4, 8) and M <= 16):
                sb = sb_quads[kk // 4][kk % 4]
            else:
                sb = loadf(gSB, nb * KB + kb)
            sas = []
            for tm in range_constexpr(TM):
                row = m0 + tm * 16 + l16
                if const_expr(M == 1 and KB_PER in (4, 8)):
                    sas.append(sa_quads[kk // 4][kk % 4])
                else:
                    sas.append(loadf(gSA, kb * M + row))
            afr = []
            for tm in range_constexpr(TM):
                row = m0 + tm * 16 + l16
                u = (row * K + kb * _BK + g * 32) // 16
                lo = load16(gA, u)
                hi = load16(gA, u + 1)
                afr.append(lo.shuffle(hi, list(range(8))))
            bfr = []
            for tn in range_constexpr(TN):
                ng = n0 // 16 + tn
                u = (ng * (16 * K) + (kb * 4 + g) * 512 + l16 * 16) // 16
                lo = load16(gB, u)
                hi = load16(gB, u + 16)
                bfr.append(lo.shuffle(hi, list(range(8))))
            return bfr, afr, sas, sb

        if const_expr(NEW):
            # Scales-first loads, PF-deep K-block prefetch, and the scale FMA of
            # each MFMA tile retired LAG tiles behind issue.
            blocks = {}
            for kk in range_constexpr(min(PF, KB_PER)):
                blocks[kk] = load_block(kk)
            fifo = []
            for kk in range_constexpr(KB_PER):
                if const_expr(kk + PF < KB_PER):
                    blocks[kk + PF] = load_block(kk + PF)
                if const_expr(PF == 0):
                    bfr, afr, sas, sb = load_block(kk)
                else:
                    bfr, afr, sas, sb = blocks.pop(kk)
                s_t = [Vec.filled(4, sas[tm] * sb, fx.Float32) for tm in range_constexpr(TM)]
                for tn in range_constexpr(TN):
                    for tm in range_constexpr(TM):
                        b_frag_t.store(bfr[tn])
                        a_frag_t.store(afr[tm])
                        c_frag_t.store(zero4)
                        fx.gemm(mma_atom, c_frag_t, b_frag_t, a_frag_t, c_frag_t)
                        part = Vec(c_frag_t.load().ir_value())
                        fifo.append((tn * TM + tm, part, s_t[tm]))
                        _drain(fifo, acc, LAG)
            _drain(fifo, acc, 0)
        else:
            for kk in range_constexpr(KB_PER):
                kb = wk * KB_PER + kk
                # weight fragments (MFMA operand A): n rows
                bfr = []
                for tn in range_constexpr(TN):
                    ng = n0 // 16 + tn
                    byte_off = ng * (16 * K) + (kb * 4 + g) * 512 + l16 * 16
                    u = byte_off // 16
                    lo = load16(gB, u)
                    hi = load16(gB, u + 16)
                    bfr.append(lo.shuffle(hi, list(range(8))))
                afr = []
                sas = []
                for tm in range_constexpr(TM):
                    row = m0 + tm * 16 + l16
                    byte_off = row * K + kb * _BK + g * 32
                    u = byte_off // 16
                    lo = load16(gA, u)
                    hi = load16(gA, u + 1)
                    afr.append(lo.shuffle(hi, list(range(8))))
                    sas.append(loadf(gSA, kb * M + row))
                sb = loadf(gSB, nb * KB + kb)
                for tn in range_constexpr(TN):
                    for tm in range_constexpr(TM):
                        b_frag_t.store(bfr[tn])
                        a_frag_t.store(afr[tm])
                        c_frag_t.store(zero4)
                        fx.gemm(mma_atom, c_frag_t, b_frag_t, a_frag_t, c_frag_t)
                        part = Vec(c_frag_t.load().ir_value())
                        s = sas[tm] * sb
                        idx = tn * TM + tm
                        acc[idx] = acc[idx] + part * s


        if const_expr(KS > 1 and RED):
            lds = fx.SharedAllocator().allocate(SharedStorage).peek()
            red = lds.red
            # Tile i is owned by wave o = i % KS; the other KS-1 waves write
            # it into compact slots (wk - o - 1) mod KS, the owner sums them.
            NT = TM * TN
            for o in range_constexpr(KS):
                if wk != o:
                    slot = (wk + (KS - 1 - o)) % KS
                    for i in range_constexpr(o, NT, KS):
                        off = (((wmn * NT + i) * (KS - 1) + slot) * 64 + lane) * 4
                        p = fx.add_offset(red.ptr, fx.make_int_tuple(off))
                        v = fx.make_view(p, fx.make_layout(4, 1))
                        v.store(acc[i])
            fx.gpu.barrier()
            for o in range_constexpr(KS):
                if wk == o:
                    for i in range_constexpr(o, NT, KS):
                        a = acc[i]
                        if const_expr(PREFETCH_RED):
                            # Issue the complete reduction read set before the
                            # dependent additions, preserving their original order.
                            partials = []
                            for j in range_constexpr(KS - 1):
                                off = (((wmn * NT + i) * (KS - 1) + j) * 64 + lane) * 4
                                p = fx.add_offset(red.ptr, fx.make_int_tuple(off))
                                v = fx.make_view(p, fx.make_layout(4, 1))
                                partials.append(Vec(v.load()))
                            fx.rocdl.sched_barrier(0)
                            for j in range_constexpr(KS - 1):
                                a = a + partials[j]
                        else:
                            for j in range_constexpr(KS - 1):
                                off = (((wmn * NT + i) * (KS - 1) + j) * 64 + lane) * 4
                                p = fx.add_offset(red.ptr, fx.make_int_tuple(off))
                                v = fx.make_view(p, fx.make_layout(4, 1))
                                a = a + Vec(v.load())
                        tn = i // TM
                        tm = i % TM
                        row = m0 + tm * 16 + l16
                        col = n0 + tn * 16 + g * 4
                        packed = a.to(fx.BFloat16).bitcast(fx.Int32)
                        fx.memref_store_vec(packed, r_i2)
                        unit = (row * C_STRIDE + col) // 4
                        fx.copy(st8, r_i2, fx.slice(gC, (fx.Int32(unit), None)))
        elif const_expr(KS > 1):
            lds = fx.SharedAllocator().allocate(SharedStorage).peek()
            red = lds.red
            # wk>0 waves write their partials, wk==0 accumulates.
            tile_elems = TM * TN * 64 * 4
            base_w = (wmn * (KS - 1) + (wk - 1)) * tile_elems
            if wk > 0:
                for i in range_constexpr(TM * TN):
                    off = base_w + (i * 64 + lane) * 4
                    p = fx.add_offset(red.ptr, fx.make_int_tuple(off))
                    v = fx.make_view(p, fx.make_layout(4, 1))
                    v.store(acc[i])
            fx.gpu.barrier()
            if wk == 0:
                for j in range_constexpr(KS - 1):
                    bj = (wmn * (KS - 1) + j) * tile_elems
                    for i in range_constexpr(TM * TN):
                        off = bj + (i * 64 + lane) * 4
                        p = fx.add_offset(red.ptr, fx.make_int_tuple(off))
                        v = fx.make_view(p, fx.make_layout(4, 1))
                        acc[i] = acc[i] + Vec(v.load())
                for tn in range_constexpr(TN):
                    for tm in range_constexpr(TM):
                        idx = tn * TM + tm
                        row = m0 + tm * 16 + l16
                        col = n0 + tn * 16 + g * 4
                        packed = acc[idx].to(fx.BFloat16).bitcast(fx.Int32)
                        fx.memref_store_vec(packed, r_i2)
                        unit = (row * C_STRIDE + col) // 4
                        fx.copy(st8, r_i2, fx.slice(gC, (fx.Int32(unit), None)))
        else:
            for tn in range_constexpr(TN):
                for tm in range_constexpr(TM):
                    idx = tn * TM + tm
                    row = m0 + tm * 16 + l16
                    col = n0 + tn * 16 + g * 4
                    packed = acc[idx].to(fx.BFloat16).bitcast(fx.Int32)
                    fx.memref_store_vec(packed, r_i2)
                    unit = (row * C_STRIDE + col) // 4
                    fx.copy(st8, r_i2, fx.slice(gC, (fx.Int32(unit), None)))

    @flyc.jit
    def launch(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        SA: fx.Tensor,
        SB: fx.Tensor,
        stream: fx.Stream = fx.Stream(None),
    ):
        gemm_kernel(A, B, C, SA, SB).launch(
            grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream
        )

    return launch


# ---------------------------------------------------------------------------
# Large-M path (m >= 512): BMx128 workgroup tile of TMx TN 16x16 wave tiles.  A
# and the preshuffled B tile of each K block are fetched with async buffer->LDS
# DMA (no staging VGPRs) into an NBUF-stage LDS ring; A is XOR-swizzled on the
# global side so each lane's DMA slot stays linear.  XCD-aware block remap.
# ---------------------------------------------------------------------------

_LARGE_MIN_M = 256


def _pick_large_config(m):
    if m >= 512 and m % 128 == 0:
        return (128, False, 4, 4, 2, 1)
    # (BM, remap, TM, TN, NBUF, SCHED).  Kernel-only us, MI355X, SCHED 0 -> 1:
    #   m=4096: (128,4,4,NBUF=2) 75.0 -> 71.1  (NBUF=3: 80.4; TN=2: 93-101)
    #   m=2048: (128,4,4,NBUF=2) 39.3 -> 37.6  (NBUF=3: 41.8)
    #   m=1024: (64,4,4,NBUF=3)  24.2 -> 21.9  (NBUF=2: 28.8; small path 34.0)
    #   m=512 : (64,2,2,NBUF=3)  14.2 -> 13.1  (NBUF=2: 18.3; small path 22.8)
    # m=1024 re-measured (kernel-trace medians, SCHED=1): (64,4,4,3) 22.4-23.0;
    # (128,2,4,3) 20.9-21.7 and (128,4,2,3) 20.8-21.9 (8 waves = 2/SIMD, 96 KiB
    # LDS); (128,4,4,NBUF 2..5) 21.8-22.7; 2-way in-WG split-K at (128,4,4,2)
    # 22.6-22.8.  No-MFMA and no-DMA variants each take ~17.5 us, so this shape
    # is bound by the DMA pipeline and MFMA time overlapping only partly, not by
    # per-wave issue.
    # SCHED 1 -> 9 (FMA carry, A/B warm|cold us, alternating order, 2 rounds):
    #   m=2048: 39.7-40.3|47.9-48.4 -> 39.2-39.8|46.9-48.0 (wins every pair)
    #   m=4096: 72.3-73.5|81.5-83.8 -> 72.2-72.4|81.8-82.7 (tie; harness
    #           81.2-81.5 -> 81.7-82.4, so m=4096 stays SCHED=1)
    #   m=1024 (128,2,4,3): 23.3|28.3 -> 23.7|29.1 (loses; stays SCHED=1)
    #   (64x128 / 128x64 wave tiles at m=4096: 74.5 / 75.9 warm, worse.)
    if m >= 4096 and m % 128 == 0:
        return (128, True, 4, 4, 2, 1)
    if m >= 2048 and m % 128 == 0:
        return (128, True, 4, 4, 2, 9)
    if m >= 1024 and m % 128 == 0:
        return (128, False, 2, 4, 3, 1)
    if m >= 1024 and m % 64 == 0:
        return (64, False, 4, 4, 3, 1)
    # m=512 (warm kernel us, interleaved): SCHED=1 NBUF=3 15.2; SCHED=8
    # NBUF=5 14.5, NBUF=4 14.7; FMA carry alone (lgkmcnt kept) 14.75; late
    # reuse alone 15.1; two K blocks per barrier 16.8-17.6; BM=32 19.4.
    # m=1024 gains nothing from SCHED=8 (21.9 -> 22.0-22.6).
    if m >= 512 and m % 64 == 0:
        return (64, False, 2, 2, 5, 8)
    # m=256 (harness us): small path 25.5 -> 21.3-21.6.  (32,1,4,3) ties,
    # NBUF=4/5 and BM=64 no better, NBUF=2 26.4.  m=128 stays on the small path
    # (_LARGE_MIN_M): every large tuple tried was 19.8-25.5 vs 19.3.
    if m >= 128 and m % 32 == 0:
        return (32, False, 2, 2, 3, 1)
    return None


def _large_cfg_ok(M, cfg, BN=128):
    """Reject tuples whose DMA partition would silently truncate in _compile_large."""
    BM, _remap, TM, TN, _nbuf, _sched = cfg
    if BN % (TN * 16) or 128 % BN or M % BM or BM % (TM * 16):
        return False
    threads = 64 * (BM // (TM * 16)) * (BN // (TN * 16))
    a_items = BM * _BK // 16 // threads
    b_items = BN * _BK // 16 // threads
    return (a_items >= 1 and a_items * threads * 16 == BM * _BK
            and b_items >= 1 and b_items * threads * 16 == BN * _BK
            and (threads // 8) % 16 == 0)


def _xcd_map(bid, grid_m, grid_n, remap):
    """Block id -> (bm, bn).  Hardware dispatches workgroup ``bid`` to XCD
    ``bid % 8``; give each XCD a compact 8(bm) x 8(bn) patch so the A and B
    slices it touches per K block are shared within its L2."""
    if remap and grid_n == 32 and grid_m == 32:
        x = bid % 8
        local = bid // 8
        bm = (x // 2) * 8 + (local % 64) // 8
        bn = (x % 2) * 16 + (local // 64) * 8 + local % 8
        return bm, bn
    if remap and grid_n == 32 and grid_m == 16:
        x = bid % 8
        local = bid // 8
        bm = (x // 4) * 8 + local // 8
        bn = (x % 4) * 8 + local % 8
        return bm, bn
    return bid // grid_n, bid % grid_n


@functools.lru_cache(maxsize=None)
def _compile_large(M, BM, remap, TM, TN, NBUF, SCHED):
    N, K = _N, _K
    C_STRIDE = N
    KB = K // _BK
    # SCHED 0: legacy single-sync loop; 1: fragment double-buffering; 8: 1 +
    # late stage reuse + FMA carry; 9: 1 + FMA carry (lgkmcnt(0) barrier kept).
    assert SCHED in (0, 1, 8, 9)
    BASE = SCHED
    LATE = 1 if BASE == 8 else 0
    CARRY = BASE in (8, 9)
    BN = 128
    WM = BM // (TM * 16)
    WN = BN // (TN * 16)
    n_waves = WM * WN
    threads = 64 * n_waves
    grid_n = N // BN
    grid_m = M // BM
    grid = grid_n * grid_m
    assert M % BM == 0
    UNITS_PER_ROW = K // 16
    A_ITEMS = BM * _BK // 16 // threads   # 16 B DMA loads per thread per K block (A)
    B_ITEMS = BN * _BK // 16 // threads   # same for B
    ROWS_PER_ITEM = threads // 8
    BUF_DW = BM * _BK // 4                # dwords per A LDS stage
    BUF_DW_B = BN * _BK // 4              # dwords per B LDS stage

    a_bytes = M * K
    b_bytes = N * K
    c_bytes = M * C_STRIDE * 2
    sa_bytes = M * KB * 4
    sb_bytes = (N // 128) * KB * 4

    @fx.struct
    class SharedStorage:
        a: fx.Array[fx.Int32, NBUF * BUF_DW, 16]
        b: fx.Array[fx.Int32, NBUF * BUF_DW_B, 16]

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def gemm_large_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, SA: fx.Tensor, SB: fx.Tensor):
        tid = fx.thread_idx.x.to(fx.Uint32)
        lane = tid % 64
        wave = tid // 64
        wn = wave % WN
        wm = wave // WN
        bid = fx.block_idx.x.to(fx.Uint32)
        bm, bn = _xcd_map(bid, grid_m, grid_n, remap)
        m_blk = bm * BM
        m0 = m_blk + wm * (TM * 16)
        n0 = bn * BN + wn * (TN * 16)

        gA = _buf_view(A, fx.Int32, a_bytes // 16, 4, a_bytes)
        gB = _buf_view(B, fx.Int32, b_bytes // 16, 4, b_bytes)
        gC = _buf_view(C, fx.Int32, c_bytes // 8, 2, c_bytes)
        gSA = _buf_view(SA, fx.Float32, M * KB, 1, sa_bytes)
        gSB = _buf_view(SB, fx.Float32, (N // 128) * KB, 1, sb_bytes)
        ld4 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        st8 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.Int32)
        dma16 = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), fx.Int32)
        mma_atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, fx.Float8E4M3FN))
        r_f1 = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float32)
        r_i2 = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)

        def loadf(view, idx):
            fx.copy(ld4, fx.slice(view, (fx.Int32(idx), None)), r_f1)
            return Vec(fx.memref_load_vec(r_f1))[0]

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_a = lds.a.ptr
        lds_b = lds.b.ptr

        def lds_load(ptr, dw_off):
            p = fx.add_offset(ptr, fx.make_int_tuple(dw_off))
            return Vec(fx.make_view(p, fx.make_layout(4, 1)).load())

        def dma(ptr, dw_off, view, unit):
            p = fx.add_offset(ptr, fx.make_int_tuple(dw_off))
            fx.copy(dma16, fx.slice(view, (fx.Int32(unit), None)), fx.make_view(p, fx.make_layout(4, 1)))

        g = lane // 16
        l16 = lane % 16

        # A swizzle: rotate the three bits of (r >> 1) & 7 before XORing
        # the 16-byte chunk index. Producer and consumer use the same row
        # selector, preserving native DMA widths and K-group boundaries.
        # DMA producer: thread writes slot (r = tid//8 + ROWS_PER_ITEM*i, c' = tid%8)
        # linearly; ROWS_PER_ITEM is a multiple of 16, so its selector is
        # invariant across DMA items and LDS buffer stages.
        a_producer_xor = (tid // 16) % 8
        a_consumer_xor = l16 // 2
        a_producer_xor = ((a_producer_xor & 3) * 2) | (a_producer_xor // 4)
        a_consumer_xor = ((a_consumer_xor & 3) * 2) | (a_consumer_xor // 4)
        a_gunit = (m_blk + tid // 8) * UNITS_PER_ROW + ((tid % 8) ^ a_producer_xor)
        # Tile row bases are multiples of 16; consumers need chunks 2g and 2g+1.
        r_dw0 = (wm * (TM * 16) + l16) * 32 + ((2 * g) ^ a_consumer_xor) * 4
        r_dw1 = (wm * (TM * 16) + l16) * 32 + ((2 * g + 1) ^ a_consumer_xor) * 4

        def issue_stage(buf, kb):
            """DMA the A and B tiles of K block kb into LDS stage buf (one async group)."""
            for i in range_constexpr(A_ITEMS):
                dma(lds_a, tid * 4 + buf * BUF_DW + i * ROWS_PER_ITEM * 32,
                    gA, a_gunit + i * ROWS_PER_ITEM * UNITS_PER_ROW + kb * 8)
            # B: per 16-row n group, a K block is one contiguous 2 KB chunk
            # (128 units); the WG's 8 n groups are copied verbatim.
            for i in range_constexpr(B_ITEMS):
                q = i * threads + tid
                dma(lds_b, q * 4 + buf * BUF_DW_B,
                    gB, (bn * (BN // 16) + q // 128) * K + kb * 128 + q % 128)
            fx.rocdl.asyncmark()

        def read_a(buf):
            afr = []
            for tm in range_constexpr(TM):
                lo = lds_load(lds_a, r_dw0 + buf * BUF_DW + tm * 16 * 32)
                hi = lds_load(lds_a, r_dw1 + buf * BUF_DW + tm * 16 * 32)
                afr.append(lo.shuffle(hi, list(range(8))))
            return afr

        def read_b(buf):
            bfr = []
            for tn in range_constexpr(TN):
                base = ((wn * TN + tn) * 128 + g * 32 + l16) * 4 + buf * BUF_DW_B
                lo = lds_load(lds_b, base)
                hi = lds_load(lds_b, base + 64)
                bfr.append(lo.shuffle(hi, list(range(8))))
            return bfr

        def load_s(kb):
            sas = [loadf(gSA, kb * M + m0 + tm * 16 + l16) for tm in range_constexpr(TM)]
            sb = loadf(gSB, bn * KB + kb)
            return sas, sb

        zero4 = Vec.filled(4, 0.0, fx.Float32)
        acc = [zero4] * (TM * TN)
        a_frag_t = fx.make_rmem_tensor(8, fx.Int32)
        b_frag_t = fx.make_rmem_tensor(8, fx.Int32)
        c_tiles = [fx.make_rmem_tensor(4, fx.Float32) for _ in range(2)]

        def mfma_block(afr, bfr, sas, sb, n_ds, carry=None, keep_last=False):
            # carry/keep_last: the last tile's scale FMA is handed to the next
            # block (drained after its first MFMA) so the wave reaches the next
            # barrier without waiting on the last MFMA.  Per-acc FMA order is
            # unchanged.
            s_t = [sas[tm] * sb for tm in range_constexpr(TM)]
            pending = None
            for j in range_constexpr(TN * TM):
                tn = j // TM
                tm = j % TM
                ct = c_tiles[j % 2]
                b_frag_t.store(bfr[tn])
                a_frag_t.store(afr[tm])
                ct.store(zero4)
                fx.gemm(mma_atom, ct, b_frag_t, a_frag_t, ct)
                part = Vec(ct.load().ir_value())
                if const_expr(j == 0 and carry is not None):
                    cidx, cpart, cs = carry
                    with _fastmath("contract"):
                        acc[cidx] = acc[cidx] + cpart * cs
                if const_expr(pending is not None):
                    pidx, ppart, ptm = pending
                    with _fastmath("contract"):
                        acc[pidx] = acc[pidx] + ppart * s_t[ptm]
                pending = (tn * TM + tm, part, tm)
            pidx, ppart, ptm = pending
            if const_expr(keep_last):
                carry_out = (pidx, ppart, s_t[ptm])
            else:
                carry_out = None
                with _fastmath("contract"):
                    acc[pidx] = acc[pidx] + ppart * s_t[ptm]
            # Interleave: MFMA j, next-block ds_read, then the FMAs of tile j-1.
            # (Issuing all reads behind the first NT-2..NT-4 MFMAs instead was
            # bitwise-equal but no faster: m=1024 +0.2-0.5 us, m=4096/2048/512
            # within noise.)
            for j in range_constexpr(TN * TM):
                fx.rocdl.sched_group_barrier(0x008, 1, 0)
                if const_expr(j < n_ds):
                    fx.rocdl.sched_group_barrier(0x100, 1, 0)
                if const_expr(j > 0 or carry is not None):
                    fx.rocdl.sched_group_barrier(0x002, 2, 0)
            if const_expr(not keep_last):
                fx.rocdl.sched_group_barrier(0x002, 2, 0)
            return carry_out

        if const_expr(BASE in (1, 8, 9)):
            # Fragment double-buffering: block kb+1's LDS reads are issued
            # between block kb's MFMAs.  The barrier at the top of iteration kb
            # publishes DMA(kb+1).  SCHED=1: it also retires every wave's reads
            # of stage kb%NBUF (explicit lgkmcnt(0)), which DMA(kb+NBUF) then
            # reuses.  SCHED=8 (late reuse + FMA carry): DMA(kb+NBUF-1) goes
            # into the stage of block kb-1, whose reads every wave consumed in
            # MFMA(kb-1) before reaching this barrier, so no lgkmcnt(0) is
            # needed and block kb+1's reads stay in flight across the next
            # barrier; and the last tile's scale FMA of each block is carried
            # into the next block, so no wave waits on its last MFMA before
            # the barrier.
            NPRE = min(NBUF - LATE, KB)
            for i in range_constexpr(NPRE):
                issue_stage(i, i)
            sas, sb = load_s(0)
            if const_expr(KB > 1):
                nsas, nsb = load_s(1)
            fx.rocdl.wait_asyncmark(NPRE - 1)
            fx.gpu.barrier()
            cur_a = read_a(0)
            cur_b = read_b(0)
            carry = None
            for kb in range_constexpr(KB):
                n_ds = 0
                if const_expr(kb + 1 < KB):
                    fx.rocdl.wait_asyncmark(min(KB - 1, kb + NBUF - 1 - LATE) - (kb + 1))
                    # Scales run two blocks ahead (block kb+1's are already in
                    # flight): a wait LLVM places on the newest scale load then
                    # finds it issued a whole block earlier.
                    if const_expr(kb + 2 < KB):
                        n2sas, n2sb = load_s(kb + 2)
                    if const_expr(BASE == 8):
                        # Raw s_barrier: gpu.barrier's workgroup release fence
                        # would add the lgkmcnt(0) this schedule removes.
                        fx.rocdl.s_barrier()
                    else:
                        fx.rocdl.s_waitcnt(0xC07F)  # lgkmcnt(0)
                        fx.gpu.barrier()
                    if const_expr(kb + NBUF - LATE < KB):
                        issue_stage((kb + NBUF - LATE) % NBUF, kb + NBUF - LATE)
                    fx.rocdl.sched_barrier(0)
                    nxt_a = read_a((kb + 1) % NBUF)
                    nxt_b = read_b((kb + 1) % NBUF)
                    n_ds = 2 * (TM + TN)
                if const_expr(CARRY):
                    carry = mfma_block(cur_a, cur_b, sas, sb, n_ds, carry, kb + 1 < KB)
                else:
                    mfma_block(cur_a, cur_b, sas, sb, n_ds)
                fx.rocdl.sched_barrier(0)
                if const_expr(kb + 1 < KB):
                    cur_a, cur_b, sas, sb = nxt_a, nxt_b, nsas, nsb
                if const_expr(kb + 2 < KB):
                    nsas, nsb = n2sas, n2sb
        else:
            # Prologue
            for i in range_constexpr(min(NBUF - 1, KB)):
                issue_stage(i, i)
            sas, sb = load_s(0)

            for kb in range_constexpr(KB):
                buf = kb % NBUF
                # Own DMA for block kb landed; the barrier makes every wave's land
                # visible and frees stage (kb-1)%NBUF for reuse.
                fx.rocdl.wait_asyncmark(min(NBUF - 2, KB - 1 - kb))
                fx.gpu.barrier()
                if const_expr(kb + NBUF - 1 < KB):
                    issue_stage((kb + NBUF - 1) % NBUF, kb + NBUF - 1)
                afr = read_a(buf)
                bfr = read_b(buf)
                if const_expr(kb + 1 < KB):
                    nsas, nsb = load_s(kb + 1)
                # Pin the prefetch ahead of this block's MFMAs.
                fx.rocdl.sched_barrier(0)
                s_t = [sas[tm] * sb for tm in range_constexpr(TM)]
                # Rotation depth 2: scale tile j after MFMA j+1 has been issued.
                pending = None
                for j in range_constexpr(TN * TM):
                    tn = j // TM
                    tm = j % TM
                    ct = c_tiles[j % 2]
                    b_frag_t.store(bfr[tn])
                    a_frag_t.store(afr[tm])
                    ct.store(zero4)
                    fx.gemm(mma_atom, ct, b_frag_t, a_frag_t, ct)
                    part = Vec(ct.load().ir_value())
                    if const_expr(pending is not None):
                        pidx, ppart, ptm = pending
                        with _fastmath("contract"):
                            acc[pidx] = acc[pidx] + ppart * s_t[ptm]
                    pending = (tn * TM + tm, part, tm)
                pidx, ppart, ptm = pending
                with _fastmath("contract"):
                    acc[pidx] = acc[pidx] + ppart * s_t[ptm]
                # Interleave: MFMA j+1, then the two v_pk_fma of tile j.
                for j in range_constexpr(TN * TM):
                    fx.rocdl.sched_group_barrier(0x008, 1, 0)
                    if const_expr(j > 0):
                        fx.rocdl.sched_group_barrier(0x002, 2, 0)
                fx.rocdl.sched_group_barrier(0x002, 2, 0)
                if const_expr(kb + 1 < KB):
                    sas, sb = nsas, nsb

        for tn in range_constexpr(TN):
            for tm in range_constexpr(TM):
                idx = tn * TM + tm
                row = m0 + tm * 16 + l16
                col = n0 + tn * 16 + g * 4
                packed = acc[idx].to(fx.BFloat16).bitcast(fx.Int32)
                fx.memref_store_vec(packed, r_i2)
                unit = (row * C_STRIDE + col) // 4
                fx.copy(st8, r_i2, fx.slice(gC, (fx.Int32(unit), None)))

    @flyc.jit
    def launch_large(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, SA: fx.Tensor, SB: fx.Tensor,
                     stream: fx.Stream = fx.Stream(None)):
        gemm_large_kernel(A, B, C, SA, SB).launch(grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream)

    return launch_large


# m=256 only (harness us, interleaved): canonical (32,F,2,2,3,1) 21.3-21.6 ->
# in-WG split-K 2 halves 20.4-20.6 (2 waves/SIMD, 16 barriers per wave, 120 KiB
# LDS, 102 VGPR).  L2-flushed kernel us: SK2 NBUF=3 18.4 (=NBUF 4, =(1,4) tile),
# NBUF=2 23.2, BM=64 22.0; S_b/S_a preload +0.3/+0.6; reduction in a dead ring
# stage without the extra barrier +0.2.  Loses at m=128 (14.8 -> 17.0) and
# m=512 (22.1 -> 22.5/29.3), so those keep their paths.
# SCHED=8 at NBUF=4 (160 KiB LDS): 11.85 -> 11.66 warm kernel us.
# 64x64 workgroup tile (BN=64, 4x64 = 256 WGs) at NBUF=4 (128 KiB), interleaved
# event us warm|cold: (32,..,NBUF 4, BN 128) 13.6|13.3 -> 12.8|12.4 (NBUF 5
# 12.9|12.7, NBUF 3 13.8|15.2, SCHED=1 13.1|12.6, TM=4 12.9|12.5, 64x32 17.3,
# 32x64 15.6); bit-exact.
_SK2_CFG = (64, False, 2, 2, 4, 8, 2, 64)  # (BM, remap, TM, TN, NBUF, SCHED, KS, BN)

# m=64 / m=128 on split-K with a narrower workgroup N tile (BN < 128) so the
# grid fills the 256 CUs: 32x32 tiles -> 4x128 = 512 WGs at m=64, 32x64 tiles
# -> 4x64 = 256 WGs at m=128; 2 waves per K half (1x2 16x16 tiles each).
# Kernel us (CUDA-graph replay, warm / 64 MiB-flushed), interleaved x3:
#   m=128: small (2,4,1,1,4) 8.17 / 8.79 -> BN=64 NBUF=5 6.24-6.38 / 7.30-7.39
#          (NBUF 4: 6.27-6.39/7.54-7.61, 6: 6.49/7.56; SCHED=1 +0.2-0.5;
#           TM=2 (1 wave/SIMD) 6.36/7.99; BN=128 BM=16 7.92/9.21; BN=32 8.1/8.3)
#   m=64 : small (1,4,1,1,8) 6.42 / 7.19 -> BN=32 NBUF=5 5.45-5.55 / 5.56-5.71
#          (NBUF 4: 5.87/6.00, 6: 5.59/5.82, 8: 5.98/6.05; BN=64 BM=16 5.3/6.4)
#   m=32/16 lose cold (BN=32: 5.63 vs 5.61; BN=64 BM=16: 6.4 vs 5.2-5.6).
_SK2_CFG_SMALL = {
    128: (32, False, 1, 2, 5, 8, 2, 64),  # (..., KS, BN)
    64: (32, False, 1, 2, 5, 8, 2, 32),
}


def _sk2_cfg_ok(M, cfg):
    """_large_cfg_ok on one K-half's thread set, plus an even K split and a
    reduction that fits in the dead B ring.  cfg[7] (optional) is BN."""
    kb = _K // _BK
    BM, _remap, TM, TN, nbuf, _sched, ks = cfg[:7]
    bn_w = cfg[7] if len(cfg) > 7 else 128
    if not _large_cfg_ok(M, cfg[:6], bn_w) or kb % ks or kb // ks < 2:
        return False
    nt = TM * TN
    red_dw = (BM // (TM * 16)) * (bn_w // (TN * 16)) * nt * 64 * 4
    return ks == 1 or (nt % 2 == 0 and red_dw <= nbuf * bn_w * _BK // 4)


@functools.lru_cache(maxsize=None)
def _compile_large_sk2(M, BM, remap, TM, TN, NBUF, SCHED, KS, BN=128):
    """_compile_large (SCHED 1 or 8) with KS independent copies of the per-K-block
    pipeline in one workgroup, each running 1/KS of the K blocks on its own
    LDS ring; partial sums are reduced through LDS at the end."""
    assert SCHED in (1, 8)
    N, K = _N, _K
    KB = K // _BK
    KBH = KB // KS
    assert 128 % BN == 0
    WM = BM // (TM * 16)
    WN = BN // (TN * 16)
    n_waves_h = WM * WN
    threads_h = 64 * n_waves_h
    threads = threads_h * KS
    grid_n = N // BN
    grid_m = M // BM
    grid = grid_n * grid_m
    assert M % BM == 0 and KB % KS == 0
    UNITS_PER_ROW = K // 16
    A_ITEMS = BM * _BK // 16 // threads_h
    B_ITEMS = BN * _BK // 16 // threads_h
    ROWS_PER_ITEM = threads_h // 8
    BUF_DW = BM * _BK // 4
    BUF_DW_B = BN * _BK // 4
    NT = TM * TN
    RED_DW = n_waves_h * NT * 64 * 4  # dwords of one half's partial tiles
    assert KS in (1, 2)
    if KS == 2:
        assert NT % 2 == 0 and RED_DW <= NBUF * BUF_DW_B

    a_bytes = M * K
    b_bytes = N * K
    c_bytes = M * N * 2
    sa_bytes = M * KB * 4
    sb_bytes = (N // 128) * KB * 4

    @fx.struct
    class SharedStorage:
        a: fx.Array[fx.Int32, KS * NBUF * BUF_DW, 16]
        b: fx.Array[fx.Int32, KS * NBUF * BUF_DW_B, 16]

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def gemm_large_sk_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, SA: fx.Tensor, SB: fx.Tensor):
        tid = fx.thread_idx.x.to(fx.Uint32)
        lane = tid % 64
        if const_expr(KS > 1):
            half = tid // threads_h
            tid_l = tid % threads_h
        else:
            half = 0
            tid_l = tid
        wave_l = tid_l // 64
        wn = wave_l % WN
        wm = wave_l // WN
        bid = fx.block_idx.x.to(fx.Uint32)
        bm, bn = _xcd_map(bid, grid_m, grid_n, remap)
        m_blk = bm * BM
        m0 = m_blk + wm * (TM * 16)
        n0 = bn * BN + wn * (TN * 16)

        gA = _buf_view(A, fx.Int32, a_bytes // 16, 4, a_bytes)
        gB = _buf_view(B, fx.Int32, b_bytes // 16, 4, b_bytes)
        gC = _buf_view(C, fx.Int32, c_bytes // 8, 2, c_bytes)
        gSA = _buf_view(SA, fx.Float32, M * KB, 1, sa_bytes)
        gSB = _buf_view(SB, fx.Float32, (N // 128) * KB, 1, sb_bytes)
        ld4 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        st8 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.Int32)
        dma16 = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), fx.Int32)
        mma_atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, fx.Float8E4M3FN))
        r_f1 = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float32)
        r_i2 = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)

        def loadf(view, idx):
            fx.copy(ld4, fx.slice(view, (fx.Int32(idx), None)), r_f1)
            return Vec(fx.memref_load_vec(r_f1))[0]

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_a = lds.a.ptr
        lds_b = lds.b.ptr

        def lds_load(ptr, dw_off):
            p = fx.add_offset(ptr, fx.make_int_tuple(dw_off))
            return Vec(fx.make_view(p, fx.make_layout(4, 1)).load())

        def dma(ptr, dw_off, view, unit):
            p = fx.add_offset(ptr, fx.make_int_tuple(dw_off))
            fx.copy(dma16, fx.slice(view, (fx.Int32(unit), None)), fx.make_view(p, fx.make_layout(4, 1)))

        g = lane // 16
        l16 = lane % 16

        # Per-half bases (global K-block offset and own LDS ring), folded once.
        kb0 = half * KBH
        ha = half * (NBUF * BUF_DW)
        hb = half * (NBUF * BUF_DW_B)
        # Match the conflict-free three-bit rotation in the unsplit LDS path.
        a_producer_xor = (tid_l // 16) % 8
        a_consumer_xor = l16 // 2
        a_producer_xor = ((a_producer_xor & 3) * 2) | (a_producer_xor // 4)
        a_consumer_xor = ((a_consumer_xor & 3) * 2) | (a_consumer_xor // 4)
        a_gunit = ((m_blk + tid_l // 8) * UNITS_PER_ROW + ((tid_l % 8) ^ a_producer_xor)
                   + kb0 * 8)
        r_dw0 = (wm * (TM * 16) + l16) * 32 + ((2 * g) ^ a_consumer_xor) * 4 + ha
        r_dw1 = (wm * (TM * 16) + l16) * 32 + ((2 * g + 1) ^ a_consumer_xor) * 4 + ha
        a_dst = tid_l * 4 + ha
        b_gu = [(bn * (BN // 16) + (i * threads_h + tid_l) // 128) * K + kb0 * 128
                + (i * threads_h + tid_l) % 128 for i in range(B_ITEMS)]
        b_dst = tid_l * 4 + hb
        rb_base = (wn * TN * 128 + g * 32 + l16) * 4 + hb
        sa_base = kb0 * M + m0 + l16
        if const_expr(BN == 128):
            sb_base = bn * KB + kb0
        else:
            # S_b is indexed by n // 128; BN < 128 puts 128 // BN blocks per row.
            sb_base = (bn // (128 // BN)) * KB + kb0

        def issue_stage(buf, kk):
            for i in range_constexpr(A_ITEMS):
                dma(lds_a, a_dst + (buf * BUF_DW + i * ROWS_PER_ITEM * 32),
                    gA, a_gunit + (i * ROWS_PER_ITEM * UNITS_PER_ROW + kk * 8))
            for i in range_constexpr(B_ITEMS):
                dma(lds_b, b_dst + (i * threads_h * 4 + buf * BUF_DW_B),
                    gB, b_gu[i] + kk * 128)
            fx.rocdl.asyncmark()

        def read_a(buf):
            afr = []
            for tm in range_constexpr(TM):
                lo = lds_load(lds_a, r_dw0 + (buf * BUF_DW + tm * 16 * 32))
                hi = lds_load(lds_a, r_dw1 + (buf * BUF_DW + tm * 16 * 32))
                afr.append(lo.shuffle(hi, list(range(8))))
            return afr

        def read_b(buf):
            bfr = []
            for tn in range_constexpr(TN):
                base = rb_base + (tn * 128 * 4 + buf * BUF_DW_B)
                lo = lds_load(lds_b, base)
                hi = lds_load(lds_b, base + 64)
                bfr.append(lo.shuffle(hi, list(range(8))))
            return bfr

        # Keep four weight scales in registers across four unrolled K blocks.
        if const_expr(M == 256):
            gSB4 = _buf_view(SB, fx.Float32, (N // 128) * KB // 4, 4, sb_bytes)
            ld_s4 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float32)
            r_s4 = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32)
            sb_quads = {}

        def load_s(kk):
            sas = [loadf(gSA, sa_base + (kk * M + tm * 16)) for tm in range_constexpr(TM)]
            if const_expr(M == 256):
                if const_expr(kk % 4 == 0):
                    fx.copy(ld_s4, fx.slice(gSB4, (fx.Int32((sb_base + kk) // 4), None)), r_s4)
                    sb_quads[kk // 4] = Vec(fx.memref_load_vec(r_s4))
                sb = sb_quads[kk // 4][kk % 4]
            else:
                sb = loadf(gSB, sb_base + kk)
            return sas, sb

        zero4 = Vec.filled(4, 0.0, fx.Float32)
        acc = [zero4] * NT
        a_frag_t = fx.make_rmem_tensor(8, fx.Int32)
        b_frag_t = fx.make_rmem_tensor(8, fx.Int32)
        c_tiles = [fx.make_rmem_tensor(4, fx.Float32) for _ in range(2)]

        def mfma_block(afr, bfr, sas, sb, n_ds, carry=None, keep_last=False):
            # carry/keep_last: the last tile's scale FMA is handed to the next
            # block (drained after its first MFMA) so the wave reaches the next
            # barrier without waiting on the last MFMA.  Per-acc FMA order is
            # unchanged.
            s_t = [sas[tm] * sb for tm in range_constexpr(TM)]
            pending = None
            for j in range_constexpr(TN * TM):
                tn = j // TM
                tm = j % TM
                ct = c_tiles[j % 2]
                b_frag_t.store(bfr[tn])
                a_frag_t.store(afr[tm])
                ct.store(zero4)
                fx.gemm(mma_atom, ct, b_frag_t, a_frag_t, ct)
                part = Vec(ct.load().ir_value())
                if const_expr(j == 0 and carry is not None):
                    cidx, cpart, cs = carry
                    with _fastmath("contract"):
                        acc[cidx] = acc[cidx] + cpart * cs
                if const_expr(pending is not None):
                    pidx, ppart, ptm = pending
                    with _fastmath("contract"):
                        acc[pidx] = acc[pidx] + ppart * s_t[ptm]
                pending = (tn * TM + tm, part, tm)
            pidx, ppart, ptm = pending
            if const_expr(keep_last):
                carry_out = (pidx, ppart, s_t[ptm])
            else:
                carry_out = None
                with _fastmath("contract"):
                    acc[pidx] = acc[pidx] + ppart * s_t[ptm]
            for j in range_constexpr(TN * TM):
                fx.rocdl.sched_group_barrier(0x008, 1, 0)
                if const_expr(j < n_ds):
                    fx.rocdl.sched_group_barrier(0x100, 1, 0)
                if const_expr(j > 0 or carry is not None):
                    fx.rocdl.sched_group_barrier(0x002, 2, 0)
            if const_expr(not keep_last):
                fx.rocdl.sched_group_barrier(0x002, 2, 0)
            return carry_out

        # SCHED=8: late stage reuse + FMA carry, see _compile_large.
        LATE = 1 if SCHED == 8 else 0
        NPRE = min(NBUF - LATE, KBH)
        for i in range_constexpr(NPRE):
            issue_stage(i, i)
        sas, sb = load_s(0)
        if const_expr(KBH > 1):
            nsas, nsb = load_s(1)
        fx.rocdl.wait_asyncmark(NPRE - 1)
        fx.gpu.barrier()
        cur_a = read_a(0)
        cur_b = read_b(0)
        carry = None
        for kk in range_constexpr(KBH):
            n_ds = 0
            if const_expr(kk + 1 < KBH):
                fx.rocdl.wait_asyncmark(min(KBH - 1, kk + NBUF - 1 - LATE) - (kk + 1))
                if const_expr(kk + 2 < KBH):
                    n2sas, n2sb = load_s(kk + 2)
                if const_expr(SCHED == 8):
                    fx.rocdl.s_barrier()
                else:
                    fx.rocdl.s_waitcnt(0xC07F)  # lgkmcnt(0)
                    fx.gpu.barrier()
                if const_expr(kk + NBUF - LATE < KBH):
                    issue_stage((kk + NBUF - LATE) % NBUF, kk + NBUF - LATE)
                fx.rocdl.sched_barrier(0)
                nxt_a = read_a((kk + 1) % NBUF)
                nxt_b = read_b((kk + 1) % NBUF)
                n_ds = 2 * (TM + TN)
            if const_expr(SCHED == 8):
                carry = mfma_block(cur_a, cur_b, sas, sb, n_ds, carry, kk + 1 < KBH)
            else:
                mfma_block(cur_a, cur_b, sas, sb, n_ds)
            fx.rocdl.sched_barrier(0)
            if const_expr(kk + 1 < KBH):
                cur_a, cur_b, sas, sb = nxt_a, nxt_b, nsas, nsb
            if const_expr(kk + 2 < KBH):
                nsas, nsb = n2sas, n2sb

        def store_tile(idx, v):
            tn = idx // TM
            tm = idx % TM
            row = m0 + tm * 16 + l16
            col = n0 + tn * 16 + g * 4
            packed = v.to(fx.BFloat16).bitcast(fx.Int32)
            fx.memref_store_vec(packed, r_i2)
            unit = (row * N + col) // 4
            fx.copy(st8, r_i2, fx.slice(gC, (fx.Int32(unit), None)))

        if const_expr(KS > 1):
            # Half h owns tiles [h*NT/2, (h+1)*NT/2); it hands the other half
            # its partials through the (now dead) B ring: region of half h is
            # lds_b[h*RED_DW/2 ...].
            NH = NT // 2
            HR = RED_DW // 2
            fx.rocdl.s_waitcnt(0xC07F)
            fx.gpu.barrier()
            for h in range_constexpr(2):
                if half == h:
                    o = 1 - h
                    for j in range_constexpr(NH):
                        off = o * HR + ((wave_l * NH + j) * 64 + lane) * 4
                        p = fx.add_offset(lds_b, fx.make_int_tuple(off))
                        fx.make_view(p, fx.make_layout(4, 1)).store(acc[o * NH + j])
            fx.gpu.barrier()
            for h in range_constexpr(2):
                if half == h:
                    for j in range_constexpr(NH):
                        off = h * HR + ((wave_l * NH + j) * 64 + lane) * 4
                        p = fx.add_offset(lds_b, fx.make_int_tuple(off))
                        # The ring is typed Int32: reinterpret the stored f32 bits.
                        pv = Vec(fx.make_view(p, fx.make_layout(4, 1)).load()).bitcast(fx.Float32)
                        v = acc[h * NH + j] + pv
                        store_tile(h * NH + j, v)
        else:
            for idx in range_constexpr(NT):
                store_tile(idx, acc[idx])

    @flyc.jit
    def launch_large_sk(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, SA: fx.Tensor, SB: fx.Tensor,
                        stream: fx.Stream = fx.Stream(None)):
        gemm_large_sk_kernel(A, B, C, SA, SB).launch(grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream)

    return launch_large_sk


def build_gemm_a8w8_blockwise_scaled_blk128x128_nt_obfloat16_bshuf16x16_asraw_n4096_k4096_module(
    *, m, n=4096, k=_K, sn=32, sk=_K // 128
):
    assert n == _N and k == _K and sn == 32 and sk == _K // 128
    M = int(m)
    lcfg = _pick_large_config(M) if M >= _LARGE_MIN_M else None
    if 256 <= M < 512 and M % 32 == 0 and _sk2_cfg_ok(M, _SK2_CFG):
        exe = _compile_large_sk2(M, *_SK2_CFG)
    elif M in _SK2_CFG_SMALL and _sk2_cfg_ok(M, _SK2_CFG_SMALL[M]):
        exe = _compile_large_sk2(M, *_SK2_CFG_SMALL[M])
    elif lcfg is not None and _large_cfg_ok(M, lcfg):
        exe = _compile_large(M, *lcfg)
    else:
        cfg = _pick_config(M)
        exe = _compile(M, *cfg)
    state = {"cf": None}

    def launch(a, b, a_scale, b_scale, out):
        args = (
            a.view(torch.int32),
            b.view(torch.int32),
            out.view(torch.int32),
            a_scale,
            b_scale,
            fx.Stream(torch.cuda.current_stream(device=a.device)),
        )
        cf = state["cf"]
        if cf is None:
            cf = flyc.compile(exe, *args)
            state["cf"] = cf
        else:
            cf(*args)

    return launch


def build_gemm_a8w8_blockwise_scaled_blk128x128_nt_7f025f_module(*, m, n=4096, k=_K, sn=32, sk=_K // 128):
    return build_gemm_a8w8_blockwise_scaled_blk128x128_nt_obfloat16_bshuf16x16_asraw_n4096_k4096_module(
        m=m, n=n, k=k, sn=sn, sk=sk
    )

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
_AKLR_CONST_AXES = {'n': 4096, 'k': _K, 'sn': 32, 'sk': _K // 128}


@_aklr_functools.lru_cache(maxsize=None)
def _aklr_launch(axes):
    return build_gemm_a8w8_blockwise_scaled_blk128x128_nt_obfloat16_bshuf16x16_asraw_n4096_k4096_module(**dict(axes))


def run(*, a, b, a_scale, b_scale, scale_major_mode, trans_b, operand_format, bias, out_dtype, out):
    """Compute gemm_a8w8_blockwise_scaled_blk128x128_nt_obfloat16_bshuf16x16_asraw_n4096_k4096 into ``out``.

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
