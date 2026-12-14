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
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import rocdl
from flydsl.expr.typing import Float8E4M3FN, Float32, T

_N = 3072
_K = 5120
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
    if m in (1, 4, 8, 16):
        # KS=5: eight of the 40 K blocks per wave (graph timer, N3072 K5120:
        # m=1 5.06->4.83, m=4 5.25->4.91, m=8 6.25->5.49, m=16 6.82->6.36 us;
        # KS=8/10 in between; m=2 and m=32 do not gain).
        return (1, 1, 1, 1, 5)
    if m <= 16:
        # One 16-wide N tile per workgroup: 256 WGs fill the 256 CUs (TN=2
        # left half idle).  Kernel us, NEW loop, warm graph replay:
        #   m=1 3.47 -> 2.99, m=8 4.13 -> 3.60, m=16 4.77 -> 4.27
        #   (KS=4 within 0.05; KS=16 +0.15; at m=32 TN=1 / TM=2 lose 1.3-1.9).
        return (1, 1, 1, 1, 8)
    if m <= 32:
        # KS=5 with deeper prefetch (_small_opts): 7.68 -> 7.43 us.
        return (1, 2, 1, 1, 5)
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
    if M in (1, 32):
        return (1, 2, 0, 1)
    if M in (2, 4):
        # M=2 (KS=8): 5.04 -> 4.94 us.
        return (1, 2, 2, 1)
    if M in (8, 16):
        return (1, 1, 0, 1)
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
    if BN % (TN * 16) or BN % 16 or _N % BN or M % BM or BM % (TM * 16):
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
def _compile_large(M, BM, remap, TM, TN, NBUF, SCHED, BN=128, ROT=0):
    N, K = _N, _K
    C_STRIDE = N
    KB = K // _BK
    # SCHED 0: legacy single-sync loop; 1: fragment double-buffering; 8: 1 +
    # late stage reuse + FMA carry; 9: 1 + FMA carry (lgkmcnt(0) barrier kept).
    assert SCHED in (0, 1, 8, 9)
    BASE = SCHED
    LATE = 1 if BASE == 8 else 0
    CARRY = BASE in (8, 9)
    assert BN % 16 == 0 and N % BN == 0 and BN % (TN * 16) == 0
    # BN not dividing 128: a wave's fragments may sit in two S_b rows.
    SB_SPLIT = 128 % BN != 0
    assert not SB_SPLIT or SCHED != 0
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

        if const_expr(ROT):
            # K-start rotation: workgroups on XCD x start at K block x*KB/8.
            rot = (bid % 8) * (KB // 8)

        def kmap(kb):
            if const_expr(ROT):
                return (rot + kb) % KB
            return kb

        def issue_stage(buf, kb):
            """DMA the A and B tiles of K block kb into LDS stage buf (one async group)."""
            kb = kmap(kb)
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

        if const_expr(SB_SPLIT):
            sb_r0 = n0 // 128
            sb_r1 = (n0 + (TN - 1) * 16) // 128
            sb_hi = [((n0 + tn * 16) // 128) != sb_r0 for tn in range(TN)]
        elif const_expr(BN == 128):
            sb_r0 = bn
        else:
            sb_r0 = bn // (128 // BN)

        def load_s(kb):
            kb = kmap(kb)
            sas = [loadf(gSA, kb * M + m0 + tm * 16 + l16) for tm in range_constexpr(TM)]
            if const_expr(SB_SPLIT):
                sb0 = loadf(gSB, sb_r0 * KB + kb)
                sb1 = loadf(gSB, sb_r1 * KB + kb)
                # Select at use (mfma_block): selecting here would wait on
                # the loads two blocks early, and vmcnt with them on the DMAs.
                sb = (sb0, sb1)
            else:
                sb = loadf(gSB, sb_r0 * KB + kb)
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
            if const_expr(SB_SPLIT):
                sbt = [sb_hi[tn].select(sb[1], sb[0]) for tn in range_constexpr(TN)]
                s_t = [sas[tm] * sbt[tn] for tn in range_constexpr(TN) for tm in range_constexpr(TM)]
            else:
                s_t = [sas[tm] * sb for tn in range_constexpr(TN) for tm in range_constexpr(TM)]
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
                pending = (tn * TM + tm, part, j)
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


# ---------------------------------------------------------------------------
# 8-wave 256x256x128 tile for large M (ping-pong LDS, raw DMA A/B loads,
# half-M single partial FIFO, permlane epilogue).
# ---------------------------------------------------------------------------


def ceildiv(numer, denom):
    return (numer + denom - 1) // denom


def _w8_buffer_resource(tensor, num_records_bytes):
    buffer = rocdl.make_buffer_tensor(tensor, num_records_bytes=num_records_bytes)
    return rocdl.get_buffer_rsrc(fx.get_iter(buffer))


def _w8_lds_byte_ptr(ptr, byte_offset):
    return fx.to_llvm_ptr(
        fx.add_offset(fx.recast_iter(fx.Uint8, ptr), fx.make_int_tuple(byte_offset))
    )


@functools.lru_cache(maxsize=None)
def compile_gemm_fp8_8wave(
    TILE_M,
    TILE_N,
    TILE_K,
    N,
    K,
    pid_swizzle=True,
    permlane_epilogue=True,
    preshuffle_b=False,
    group_m=4,
    split_wait=False,
):
    """Compile the half-M single-FIFO blockscale kernel with raw A/B DMA.

    Scalar B scales, one-phase-ahead B_l reads, and four scalar FMAs per new
    MFMA retain the validated split pipeline. There are no s_setprio changes.
    preshuffle_b uses the FP8 (16, 16) weight shuffle, without gate/up interleave.
    Its coalesced raw B DMA retains the plain path's load count and scheduling.
    B scales use scalar buffer loads directly, without LDS staging.
    """
    assert (TILE_M, TILE_N, TILE_K) in ((256, 256, 128), (128, 256, 128))
    if preshuffle_b:
        assert N % 16 == 0 and K % 256 == 0
    # NA = number of 128-row A halves per workgroup tile (2: 256x256, 1: 128x256).
    NA = TILE_M // 128
    assert NA == 1 or not split_wait
    BLOCK_M = 128
    BLOCK_N = TILE_N // 2
    BLOCK_K = TILE_K
    # BLOCK_M is split into two halves to reduce A VGPRs.
    M_SLICES = 2
    PHASE_M_REP = BLOCK_M // 32 // M_SLICES
    assert N % 8 == 0
    # Only descriptor-relative WG spans, including speculative prefetches,
    # must fit signed i32. Whole matrices may extend past 4 GiB.
    assert TILE_M * K + 2 * TILE_K < 2**31
    assert TILE_N * K + 2 * TILE_K * (16 if preshuffle_b else 1) < 2**31
    assert TILE_M * N * 2 < 2**31
    element_type = fx.Float8E4M3FN
    elements_per_128b = 16  # 128bit / fp8(8bit)
    scaleA_stride = K // 128
    scaleB_rows = TILE_N // 128
    scaleB_elems = scaleB_rows * scaleA_stride

    @flyc.jit
    def get_pids_950(pid, M, GRID_MN, NUM_XCDS, GROUP_SIZE_M):
        num_pid_m = (M + TILE_M - 1) // TILE_M
        num_pid_n = ceildiv(N, TILE_N)
        if const_expr(NUM_XCDS != 1):
            pids_per_xcd = (GRID_MN + NUM_XCDS - 1) // NUM_XCDS
            tall_xcds = GRID_MN % NUM_XCDS
            tall_xcds = (tall_xcds == 0).select(NUM_XCDS, tall_xcds)
            xcd = pid % NUM_XCDS
            local_pid = pid // NUM_XCDS
            if xcd < tall_xcds:
                pid = xcd * pids_per_xcd + local_pid
            else:
                pid = (
                    tall_xcds * pids_per_xcd
                    + (xcd - tall_xcds) * (pids_per_xcd - 1)
                    + local_pid
                )
        if const_expr(GROUP_SIZE_M == 1):
            pid_m = pid // num_pid_n
            pid_n = pid % num_pid_n
        else:
            num_pid_in_group = GROUP_SIZE_M * num_pid_n
            group_id = pid // num_pid_in_group
            first_pid_m = group_id * GROUP_SIZE_M
            remaining_pid_m = num_pid_m - first_pid_m
            group_size_m = (remaining_pid_m < GROUP_SIZE_M).select(
                remaining_pid_m, GROUP_SIZE_M
            )
            pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
            pid_n = (pid % num_pid_in_group) // group_size_m
        return pid_m, pid_n

    # Pad each eight rows by 16 bytes and each sixteen rows by another 32.
    A_GROUP = 8 * BLOCK_K + 16
    a_lds_elems = (BLOCK_M // 16) * (2 * A_GROUP + 32)

    # A/B ping-pong tiles use 132 KiB; ScaleA uses another 4 KiB.
    # ScaleB is wave-uniform and stays on the scalar global-memory path.
    if NA == 2:

        @fx.struct
        class LDS:
            a_t0: fx.Array[Float8E4M3FN, a_lds_elems, 16]
            a_b0: fx.Array[Float8E4M3FN, a_lds_elems, 16]
            a_t1: fx.Array[Float8E4M3FN, a_lds_elems, 16]
            a_b1: fx.Array[Float8E4M3FN, a_lds_elems, 16]
            b_l0: fx.Array[Float8E4M3FN, a_lds_elems, 16]
            b_l1: fx.Array[Float8E4M3FN, a_lds_elems, 16]
            b_r0: fx.Array[Float8E4M3FN, a_lds_elems, 16]
            b_r1: fx.Array[Float8E4M3FN, a_lds_elems, 16]
            # scale a ping-pong LDS
            scale_a0: fx.Array[Float32, 512, 4]
            scale_a1: fx.Array[Float32, 512, 4]

    else:

        @fx.struct
        class LDS:
            a_t0: fx.Array[Float8E4M3FN, a_lds_elems, 16]
            a_t1: fx.Array[Float8E4M3FN, a_lds_elems, 16]
            b_l0: fx.Array[Float8E4M3FN, a_lds_elems, 16]
            b_l1: fx.Array[Float8E4M3FN, a_lds_elems, 16]
            b_r0: fx.Array[Float8E4M3FN, a_lds_elems, 16]
            b_r1: fx.Array[Float8E4M3FN, a_lds_elems, 16]
            scale_a0: fx.Array[Float32, 512, 4]
            scale_a1: fx.Array[Float32, 512, 4]

    @flyc.kernel(known_block_size=[512, 1, 1])
    def gemm_kernel(
        argA: fx.Tensor,
        argB: fx.Tensor,
        argC: fx.Tensor,
        argScaleA: fx.Tensor,
        argScaleB: fx.Tensor,
        M: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave_id = tid // 64
        num_pid_n = ceildiv(N, TILE_N)
        if const_expr(pid_swizzle):
            # Match launch grid; the restricted target prevents OCKL inlining.
            grid_mn = ceildiv(M, TILE_M) * num_pid_n
            bid_x, bid_y = get_pids_950(fx.block_idx.x, M, grid_mn, 8, group_m)
        else:
            bid_x = fx.block_idx.x // num_pid_n
            bid_y = fx.block_idx.x % num_pid_n

        # Rebase global pointers in i64 before building buffer descriptors.
        # All DMA/store offsets below are local to this WG; physical row
        # strides and the ScaleA/ScaleB descriptors remain unchanged.
        a_iter = fx.add_offset(
            fx.recast_iter(element_type, fx.get_iter(argA)),
            fx.Int64(bid_x) * TILE_M * K,
        )
        b_iter = fx.add_offset(
            fx.recast_iter(element_type, fx.get_iter(argB)),
            fx.Int64(bid_y) * TILE_N * K,
        )
        c_iter = fx.add_offset(
            fx.get_iter(argC),
            fx.Int64(bid_x) * TILE_M * N + fx.Int64(bid_y) * TILE_N,
        )
        a_rows_left = M - bid_x * TILE_M
        b_rows_left = N - bid_y * TILE_N
        a_rows = (a_rows_left < TILE_M).select(a_rows_left, TILE_M)
        b_rows = (b_rows_left < TILE_N).select(b_rows_left, TILE_N)
        C_2d = fx.make_view(c_iter, fx.make_layout((TILE_M, TILE_N), (N, 1)))

        a_num_bytes = a_rows * K
        b_num_bytes = b_rows * K

        def dma_resource(src_iter, num_bytes, byte_offset):
            base = fx.add_offset(
                fx.recast_iter(fx.Uint8, src_iter), fx.Int64(byte_offset)
            )
            # Keep the original end address, including empty tail halves.
            remaining = num_bytes - byte_offset
            remaining = (remaining > 0).select(remaining, fx.Int32(0))
            return rocdl.get_buffer_rsrc(
                rocdl.make_buffer_ptr(base, num_records_bytes=remaining)
            )

        # Include row-stride gaps, but stop at the last valid row/column.
        C = rocdl.make_buffer_tensor(
            C_2d, num_records_bytes=((a_rows - 1) * N + b_rows) * 2
        )

        ### all needed copy atom
        buffer_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), element_type)
        lds_copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), element_type)

        ### Allocate LDS.
        lds = fx.SharedAllocator().allocate(LDS).peek()

        # ScaleB still needs a global descriptor for the two scalar K-tile loads.
        scaleB_rsrc = _w8_buffer_resource(
            argScaleB,
            num_records_bytes=ceildiv(N, 128) * scaleA_stride * 4,
        )

        ### read LDS layout and write LDS layout. AC copy tile
        ### LDS using dual padding to avoid swizzle. each 8 rows padded 16 elements and each 16 rows padded another 32 elements.
        _wr = fx.make_layout(
            ((8, 2, BLOCK_M // 16), BLOCK_K),
            ((BLOCK_K, 8 * BLOCK_K + 16, 2 * (8 * BLOCK_K + 16) + 32), 1),
        )
        _rd = fx.make_layout(
            ((2, BLOCK_M // 16, 8), (32, BLOCK_K // 32)),
            ((8 * BLOCK_K + 16, 2 * (8 * BLOCK_K + 16) + 32, BLOCK_K), (1, 32)),
        )
        ### LDS A write layout and read layout.
        ldsA_t_wr = [fx.make_view(lds.a_t0.ptr, _wr), fx.make_view(lds.a_t1.ptr, _wr)]
        ldsA_t_rd = [fx.make_view(lds.a_t0.ptr, _rd), fx.make_view(lds.a_t1.ptr, _rd)]
        if const_expr(NA == 2):
            ldsA_b_wr = [
                fx.make_view(lds.a_b0.ptr, _wr),
                fx.make_view(lds.a_b1.ptr, _wr),
            ]
            ldsA_b_rd = [
                fx.make_view(lds.a_b0.ptr, _rd),
                fx.make_view(lds.a_b1.ptr, _rd),
            ]
        ### LDS B would have different read layout when preshuffled.
        ### LDS B write layout is not useless when preshuffled.
        if const_expr(preshuffle_b):
            # [N, K] weight is preshuffled to [N//16, K//128, 4k2, 2k1, 16n0, 16k0] layout
            # in LDS[128n, 128k] is preshuffled to [8n1, 4k2, 2k1, 16n0, 16k0] layout
            # k_perm still assigns each MFMA lane the same contiguous 32 K values.
            _b_rd = fx.make_layout(
                ((16, BLOCK_N // 16), (16, BLOCK_K // 16)),
                ((16, BLOCK_K * 16), (1, 256)),
            )
        else:
            _b_rd = _rd
        ldsB_l_wr = [fx.make_view(lds.b_l0.ptr, _wr), fx.make_view(lds.b_l1.ptr, _wr)]
        ldsB_r_wr = [fx.make_view(lds.b_r0.ptr, _wr), fx.make_view(lds.b_r1.ptr, _wr)]
        ldsB_l_rd = [
            fx.make_view(lds.b_l0.ptr, _b_rd),
            fx.make_view(lds.b_l1.ptr, _b_rd),
        ]
        ldsB_r_rd = [
            fx.make_view(lds.b_r0.ptr, _b_rd),
            fx.make_view(lds.b_r1.ptr, _b_rd),
        ]

        # MMA computes transposed C: B is operand A, A is operand B.
        # The (4,2) MMA wave grid therefore partitions four N and two M groups.
        mma_atom = fx.make_mma_atom(
            fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, element_type)
        )
        mma_atom = fx.atom_set_value(mma_atom, "scale_a", fx.Int32(0))
        mma_atom = fx.atom_set_value(mma_atom, "scale_b", fx.Int32(0))
        ### Scaled-MFMA specification: k_perm = fx.make_layout(((16, 2), 4), ((1, 64), 16)).
        ### Each lane processes 32 K elements in two contiguous 16-element segments.
        ### Here each lane instead processes 32 consecutive K elements. Applying the
        ### same permutation to A and B preserves the result despite the different mapping.
        ### The specification decomposes A as: A [16m, 128k] -> [16m, [2k2, 4k1, 16k0]].
        ### The current mapping is equivalent to decomposing and then permuting A:
        ### A.view(16, 2, 4, 16).permute(0, 2, 1, 3).contineous().view(16,128)
        ### A*B = A.view(16, 2, 4, 16).permute(0, 2, 1, 3).contineous().view(16,128) * B.view(16, 2, 4, 16).permute(0, 2, 1, 3).contineous().view(16,128)
        k_perm = fx.make_layout((32, 4), (1, 32))
        # 8waves: 4 waves on MMA 'logical M' dimension(operand A) and 2 waves  on MMA 'logical N' dimension(operand B)
        tiled_mma = fx.make_tiled_mma(
            mma_atom, fx.make_layout((4, 2, 1), (1, 4, 0)), (None, None, k_perm)
        )
        # 8waves: tensor A is the MFMA operand B, tensor B is the MFMA operand A.
        # physical A is operand B and physical B is operand A.
        # In physical world, 2 waves on real M(logical N) dimension and 4 waves on real N(logical M) dimension.
        copy_a = fx.make_tiled_copy_B(lds_copy_atom, tiled_mma).get_slice(tid)
        copy_b = fx.make_tiled_copy_A(lds_copy_atom, tiled_mma).get_slice(tid)
        s2r_src0_B_l = copy_b.partition_S(ldsB_l_rd[0])
        s2r_src0_B_r = copy_b.partition_S(ldsB_r_rd[0])
        s2r_src1_B_l = copy_b.partition_S(ldsB_l_rd[1])
        s2r_src1_B_r = copy_b.partition_S(ldsB_r_rd[1])

        thr_mma = tiled_mma.thr_slice(tid)

        def _a_m_slice_view(src, m_slice):
            return fx.flat_divide(src, (BLOCK_M // M_SLICES, BLOCK_K))[
                None, None, m_slice, 0
            ]

        # Both M slices reuse 16 A dwords per lane. The WG and full C
        # fragments stay 256x256.
        frag_A_t = thr_mma.make_fragment_B(_a_m_slice_view(ldsA_t_rd[0], 0))
        if const_expr(NA == 1):
            # 128-row tile: both A M-slices stay in registers for the K tile.
            frag_A_t1 = thr_mma.make_fragment_B(_a_m_slice_view(ldsA_t_rd[0], 1))
            dest_frag_A_t1 = copy_a.retile(frag_A_t1)
        frag_B_l = thr_mma.make_fragment_A(ldsB_l_rd[0])
        frag_B_r = thr_mma.make_fragment_A(ldsB_r_rd[0])

        dest_frag_A_t = copy_a.retile(frag_A_t)
        dest_frag_B_l = copy_b.retile(frag_B_l)
        dest_frag_B_r = copy_b.retile(frag_B_r)

        # Four full accumulators survive both M slices; only the partial FIFO shrinks.
        bC_tl = fx.flat_divide(C, (BLOCK_M, BLOCK_N))[None, None, 0, 0]
        bC_tl = fx.composition(
            bC_tl, fx.make_ordered_layout((BLOCK_N, BLOCK_M), (1, 0))
        )

        frag_C_tl = thr_mma.make_fragment_C(bC_tl)
        frag_C_tr = thr_mma.make_fragment_C(bC_tl)
        if const_expr(NA == 2):
            frag_C_bl = thr_mma.make_fragment_C(bC_tl)
            frag_C_br = thr_mma.make_fragment_C(bC_tl)
        # frag_P VGPRs is half of frag_C_tl VGPRs.
        c_slice = fx.flat_divide(bC_tl, (BLOCK_N, BLOCK_M // M_SLICES))[
            None, None, 0, 0
        ]
        frag_P = thr_mma.make_fragment_C(c_slice)  # One 16-f32 FIFO.

        N_REP = BLOCK_N // 64
        ### Ascale layout: groups = K //128, [groups, M//256, 256m]
        ### Each K iteration needs 256 scales for its 256 rows (A top + A bottom).
        ### Each lane loads one dword. The 512 lanes load two copies of the same
        ### 256 A scales, so there are only 256 distinct scale values.
        scaleA_iter = fx.get_iter(argScaleA)
        scaleA_num_bytes = M * scaleA_stride * 4
        lane_id = tid % 64
        wave_m = wave_id // 4
        scale_a_lds = [
            fx.make_view(lds.scale_a0.ptr, fx.make_layout(512, 1)),
            fx.make_view(lds.scale_a1.ptr, fx.make_layout(512, 1)),
        ]
        scale_lds_copy_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        scale_wave_dst_offset = rocdl.readfirstlane(T.i32, (tid * 4).ir_value())

        def _scale_dst_ptr(root_view, byte_offset):
            return _w8_lds_byte_ptr(fx.get_iter(root_view), byte_offset)

        scale_row = tid % TILE_M
        scale_lane_src_offset = scale_row * 4
        scale_src_tile_base = bid_x * TILE_M * 4

        def async_copy_scale_a(lds_idx, ki):
            scale_dst = _scale_dst_ptr(scale_a_lds[lds_idx], scale_wave_dst_offset)
            rsrc = dma_resource(
                scaleA_iter, scaleA_num_bytes, scale_src_tile_base + ki * M * 4
            )
            rocdl.raw_ptr_buffer_load_lds(
                rsrc,
                scale_dst,
                fx.Int32(4),
                scale_lane_src_offset,
                fx.Int32(0),
                fx.Int32(0),
                fx.Int32(0),
            )

        def load_scale_b_inline(ki):
            addr = (bid_y * scaleB_elems + ki) * 4
            result_type = ir.Type.parse("!llvm.struct<(f32, f32)>")
            result = _llvm.inline_asm(
                result_type,
                [
                    scaleB_rsrc,
                    addr.ir_value(),
                    (addr + scaleA_stride * 4).ir_value(),
                ],
                "s_buffer_load_dword $0, $2, $3\n" "s_buffer_load_dword $1, $2, $4",
                "=&s,=&s,s,s,s,~{memory}",
                has_side_effects=True,
            )
            return Vec.from_elements(
                [
                    fx.Float32(_llvm.extractvalue(T.f32, result, [0])),
                    fx.Float32(_llvm.extractvalue(T.f32, result, [1])),
                ],
                fx.Float32,
            )

        # Default use the s_buffer_load_dword inline version because of current LLVM version bug.
        # scalar buffer lowering pass: SITargetLowering::lowerSBuffer()  can't accept MachineMemOperand argument
        # LLVM can't know the buffer source location. So extra waitcnt would be added by LLVM later and perf drop greatly.
        # LLVM upstreaming version llvm.amdgcn.ptr.s.buffer.load can handle this.
        # WA: use the inline for now and avoid the performance drop caused by the current LLVM bug.

        load_scale_b = load_scale_b_inline

        def lds_rd_scale_a(buf, bottom, m_slice=0):
            half_offset = bottom * BLOCK_M
            wave_copy_offset = wave_m * TILE_M
            scales = []
            for m0 in range_constexpr(PHASE_M_REP):
                scale_offset = (
                    wave_copy_offset
                    + half_offset
                    + wave_m * 16
                    + lane_id % 16
                    + (m_slice * PHASE_M_REP + m0) * 32
                )
                scale_src = fx.make_view(
                    fx.add_offset(
                        lds.scale_a0.ptr if buf == 0 else lds.scale_a1.ptr,
                        scale_offset,
                    ),
                    fx.make_layout(1, 1),
                )
                scale_frag = fx.make_fragment_like(scale_src)
                fx.copy(scale_lds_copy_atom, scale_src, scale_frag)
                scales.append(Vec(scale_frag.load())[0])
            return Vec.from_elements(scales, fx.Float32)

        def do_gemm(
            frag_C,
            frag_B,
            frag_A,
            dq_scale_a,
            dq_scale_b,
            dq_m_slice,
        ):
            # Half-M pipeline: M_SLICES=2, PHASE_M_REP=2, N_REP=2.
            # Per-lane fragment shapes for the 256x256x128 WG:
            #   frag_A [Kval, Mrep, Krep]: (32,2,1) fp8 -> 16 dwords
            #   frag_B [Kval, Nrep, Krep]: (32,2,1) fp8 -> 16 dwords
            #   frag_C [Cval, Nrep, Mrep]: (4,2,4) f32  -> 32 dwords/quadrant
            #   frag_P [Cval, Nrep, Mrep]: (4,2,2) f32  -> 16 dwords
            # These are logical register equivalents per fragment, not
            # additive physical VGPR allocations. A storage is reused across
            # M slices; both B fragments and all four C quadrants stay live.
            # One P FIFO is reused across slices/quadrants. dq_scale_a has
            # two f32 values; dq_scale_b is one wave-uniform scalar.

            # frag_P holds the previous phase's unscaled K128 dot product.
            # dq_scale_a/b and dq_m_slice describe that partial, not the current A/B.
            # Retire it into frag_C with FP32 FMA before reusing frag_P for the
            # current phase's MFMA, which starts from a zero accumulator.

            # Compiler-only sched_barrier fences preserve 4 scalar FMAs ->
            # 1 MFMA; the launch's -packed-fp32-ops disables FP32 packing.
            # This compute block uses fx.fma and the MFMA intrinsic, not
            # inline asm/early-clobber constraints. WG sync stays in the caller.

            # Hide the v_fmac_f32_e32 with mfma
            # v_mul_f32_e32 v18, s49, v18
            # v_fmac_f32_e32 v28, v14, v18
            # v_fmac_f32_e32 v29, v15, v18
            # v_fmac_f32_e32 v30, v16, v18
            # v_fmac_f32_e32 v31, v17, v18
            # v_mfma_f32_16x16x128_f8f6f4 v[14:17], v[168:175], v[194:201], 0....
            for m0 in range_constexpr(PHASE_M_REP):
                dq_scale = Vec(dq_scale_a)[m0] * dq_scale_b
                rocdl.sched_barrier(0)
                for n0 in range_constexpr(N_REP):
                    sub_frag_C = frag_C[None, n0, dq_m_slice * PHASE_M_REP + m0]
                    sub_frag_P = frag_P[None, n0, m0]
                    partial = Vec(sub_frag_P.load())
                    accum = Vec(sub_frag_C.load())
                    values = []
                    for elem in range_constexpr(4):
                        values.append(fx.fma(partial[elem], dq_scale, accum[elem]))
                    sub_frag_C.store(Vec.from_elements(values, fx.Float32))
                    rocdl.sched_barrier(0)
                    sub_frag_P.store(
                        rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                            T.vec(4, T.f32),
                            [
                                Vec(frag_B[None, n0, 0].load()).bitcast(fx.Int32),
                                Vec(frag_A[None, m0, 0].load()).bitcast(fx.Int32),
                                Vec.filled(4, 0.0, fx.Float32),
                                0,
                                0,
                                0,
                                fx.Int32(0),
                                0,
                                fx.Int32(0),
                            ],
                        )
                    )
                    rocdl.sched_barrier(0)

        num_tiles = K // BLOCK_K
        assert num_tiles % 2 == 0

        def begin_compute_phase():
            rocdl.sched_barrier(0)
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

        def end_compute_phase():
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

        _s2r_Bl = [s2r_src0_B_l, s2r_src1_B_l]
        _s2r_Br = [s2r_src0_B_r, s2r_src1_B_r]

        def lds_rd_At(lds_idx, m_slice=0, dest=None):
            src = copy_a.partition_S(_a_m_slice_view(ldsA_t_rd[lds_idx], m_slice))
            fx.copy(lds_copy_atom, src, dest_frag_A_t if dest is None else dest)

        def lds_rd_Ab(lds_idx, m_slice=0):
            src = copy_a.partition_S(_a_m_slice_view(ldsA_b_rd[lds_idx], m_slice))
            fx.copy(lds_copy_atom, src, dest_frag_A_t)

        def lds_rd_Bl(lds_idx):
            fx.copy(lds_copy_atom, _s2r_Bl[lds_idx], dest_frag_B_l, pred=None)

        def lds_rd_Br(lds_idx):
            fx.copy(lds_copy_atom, _s2r_Br[lds_idx], dest_frag_B_r, pred=None)

        # Scalar LDS bases plus static chunk offsets avoid per-load address
        # VGPRs. A and unshuffled B share the grouped-row / dual-padding map.
        _elem_bytes = element_type.width // 8  # fp8 = 1

        def dma_dst_ptr(root_view, byte_offset):
            # Keep a typed byte pointer until the final raw-DMA boundary,
            # so subsequent static chunk offsets stay byte-addressed.
            return fx.add_offset(
                fx.recast_iter(fx.Uint8, fx.get_iter(root_view)),
                fx.make_int_tuple(byte_offset),
            )

        # pyhip g2s TV layout: 512 threads = 64 rows x 8 K groups; 1x16 FP8 per thread.
        _g2s_tile, _g2s_tv = fx.make_layout_tv(
            fx.make_layout((8 * 8, 8), (8, 1)),
            fx.make_layout((1, elements_per_128b), (1, 1)),
        )
        _copy_g2s = fx.make_tiled_copy(buffer_copy_atom, _g2s_tv, _g2s_tile).get_slice(
            tid
        )
        _dst_stride = _copy_g2s.partition_D(ldsA_t_wr[0]).stride[1].to_py_value()

        # Per-wave LDS base in the dual-padding layout; readfirstlane is called once.
        _a_wave_off_elems = wave_id % 2 * (8 * BLOCK_K + 16) + wave_id // 2 * (
            2 * (8 * BLOCK_K + 16) + 32
        )
        _a_wave_off_bytes = rocdl.readfirstlane(
            T.i32, (_a_wave_off_elems * _elem_bytes).ir_value()
        )
        _b_wave_off_bytes = _a_wave_off_bytes  # Unshuffled B uses the same layout as A.

        dma_aT_dst = [
            dma_dst_ptr(ldsA_t_wr[0], _a_wave_off_bytes),
            dma_dst_ptr(ldsA_t_wr[1], _a_wave_off_bytes),
        ]
        if const_expr(NA == 2):
            dma_aB_dst = [
                dma_dst_ptr(ldsA_b_wr[0], _a_wave_off_bytes),
                dma_dst_ptr(ldsA_b_wr[1], _a_wave_off_bytes),
            ]
        dma_bL_dst = [
            dma_dst_ptr(ldsB_l_wr[0], _b_wave_off_bytes),
            dma_dst_ptr(ldsB_l_wr[1], _b_wave_off_bytes),
        ]
        dma_bR_dst = [
            dma_dst_ptr(ldsB_r_wr[0], _b_wave_off_bytes),
            dma_dst_ptr(ldsB_r_wr[1], _b_wave_off_bytes),
        ]

        # Per-thread (row, k) source mapping, matching pyhip a_lane_row = tid//8.
        a_lane_row = tid // 8
        a_lane_k = tid % 8 * elements_per_128b
        # Each group of 8 lanes copies one row per load (16 FP8 elements per lane).
        # 8 lane-rows per wave would divide BM/BN into 8 groups. each group is 16m/16n(16 contineous rows/columns).
        # 2 contineous lane-rows would have load A/B with stride of 16m/16n.
        a_local_row = a_lane_row % 8 * (BLOCK_M // 8) + a_lane_row // 8
        lane_src_offset = (a_local_row * K + a_lane_k) * _elem_bytes
        slice_chunk_src_offsets = [
            [
                lane_src_offset + (half * BLOCK_M + chunk * 8) * K * _elem_bytes
                for chunk in range_constexpr(BLOCK_M // 64)
            ]
            for half in range_constexpr(2)
        ]

        def raw_g2s(src_iter, num_bytes, dst_base, half, ki):
            byte_offset = fx.Int32(ki) * BLOCK_K * _elem_bytes
            rsrc = dma_resource(src_iter, num_bytes, byte_offset)
            for chunk in range_constexpr(BLOCK_M // 64):
                dest_lds_m0 = _w8_lds_byte_ptr(
                    dst_base,
                    chunk * _dst_stride * _elem_bytes,
                )
                rocdl.raw_ptr_buffer_load_lds(
                    rsrc,
                    dest_lds_m0,
                    fx.Int32(16),
                    slice_chunk_src_offsets[half][chunk],
                    fx.Int32(0),
                    fx.Int32(0),
                    fx.Int32(0),
                )

        if const_expr(preshuffle_b):
            # Each wave copies a contiguous 16x64-byte block; two instructions
            # per quadrant retain the existing pipeline's vmcnt accounting.
            # [N//16, K//128, 4k2, 2k1, 16n0, 16k0] view as [N//16, K//128, 2k3, 2k2, 2k1, 16n0, 16k0]
            # [2k2, 2k1, 16n0, 16k0] is tile for one  DWORDx4 copy per wave.
            # Global offset(n,k) = (n//16)*16*K + (k//16)*256
            #                       + (n%16)*16 + k%16.
            src_voffset = (
                (wave_id // 2) * 16 * K + (wave_id % 2) * 1024 + (tid % 64) * 16
            )
            preshuffle_slice_chunk_src_offsets = [
                [
                    src_voffset + (quadrant * BLOCK_N + chunk * 64) * K
                    for chunk in range_constexpr(2)
                ]
                for quadrant in range_constexpr(2)
            ]
            lds_wave_offset = rocdl.readfirstlane(T.i32, (wave_id * 1024).ir_value())

            def preshuffle_g2s(root_view, quadrant, ki):
                byte_offset = fx.Int32(ki) * BLOCK_K * 16
                rsrc = dma_resource(b_iter, b_num_bytes, byte_offset)
                for chunk in range_constexpr(2):
                    dest_lds_m0 = _w8_lds_byte_ptr(
                        fx.get_iter(root_view), lds_wave_offset + chunk * 8192
                    )
                    rocdl.raw_ptr_buffer_load_lds(
                        rsrc,
                        dest_lds_m0,
                        fx.Int32(16),
                        preshuffle_slice_chunk_src_offsets[quadrant][chunk],
                        fx.Int32(0),
                        fx.Int32(0),
                        fx.Int32(0),
                    )

        def async_copy_At(lds_idx, ki):
            raw_g2s(a_iter, a_num_bytes, dma_aT_dst[lds_idx], 0, ki)

        def async_copy_Ab(lds_idx, ki):
            raw_g2s(
                a_iter,
                a_num_bytes,
                dma_aB_dst[lds_idx],
                1,
                ki,
            )

        def async_copy_Bl(lds_idx, ki):
            if const_expr(preshuffle_b):
                preshuffle_g2s(ldsB_l_rd[lds_idx], 0, ki)
            else:
                raw_g2s(b_iter, b_num_bytes, dma_bL_dst[lds_idx], 0, ki)

        def async_copy_Br(lds_idx, ki):
            if const_expr(preshuffle_b):
                preshuffle_g2s(ldsB_r_rd[lds_idx], 1, ki)
            else:
                raw_g2s(
                    b_iter,
                    b_num_bytes,
                    dma_bR_dst[lds_idx],
                    1,
                    ki,
                )

        if const_expr(NA == 1):
            # 128x256 tile: one A half, 4 DOT phases per K128 tile.
            # Both A M-slices (A0, A1) and their ScaleA are read once per tile.
            # | phase | MFMA  | DQ retire   | LDS read (slot)        | AC (slot,tile) / wait        |
            # |-------|-------|-------------|------------------------|------------------------------|
            # | TL s0 | A0*B0 | TR s1 (k-1) | A0, A1, SA (t); SB smem| -                            |
            # | TR s0 | A0*B1 | TL s0       | B1 (t)                 | A (t,k+2), SA (t,k+2)        |
            # | TL s1 | A1*B0 | TR s0       | -                      | B0, B1 (t,k+2); vmcnt(7)     |
            # | TR s1 | A1*B1 | TL s1       | B0 (u,k+1)             | -                            |
            # A slot is rewritten >= 2 own barriers after its last read and
            # read >= 2 own barriers after the vmcnt that covers it, which
            # covers the one-barrier offset between the two wave groups.
            rocdl.sched_barrier(0)
            async_copy_scale_a(lds_idx=0, ki=fx.Int32(0))
            rocdl.sched_barrier(0)
            async_copy_Bl(lds_idx=0, ki=0)
            rocdl.sched_barrier(0)
            async_copy_At(lds_idx=0, ki=0)
            rocdl.sched_barrier(0)
            async_copy_Br(lds_idx=0, ki=0)
            rocdl.sched_barrier(0)
            if wave_id >= 4:
                rocdl.s_barrier()
            frag_C_tl.fill(0)
            frag_C_tr.fill(0)
            rocdl.s_waitcnt(vmcnt=2)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)
            async_copy_Bl(lds_idx=1, ki=1)
            rocdl.sched_barrier(0)
            async_copy_At(lds_idx=1, ki=1)
            rocdl.sched_barrier(0)
            async_copy_scale_a(lds_idx=1, ki=fx.Int32(1))
            rocdl.sched_barrier(0)
            async_copy_Br(lds_idx=1, ki=1)
            rocdl.sched_barrier(0)
            rocdl.s_waitcnt(vmcnt=7)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

            lds_rd_Bl(0)
            if const_expr(split_wait):
                # B0 slot 0 is rewritten in the first TL s0: two more own
                # barriers after its read keep the WAR distance.
                rocdl.s_waitcnt(lgkmcnt=0)
                rocdl.s_barrier()
                rocdl.s_barrier()
                rocdl.sched_barrier(0)

            frag_P.fill(0)
            fifo_scale_a_1 = Vec.filled(PHASE_M_REP, 0.0, fx.Float32)
            fifo_scale_b_1 = fx.Float32(0)

            for kidx in range(0, num_tiles, 2):
                fifo_scale_a_0 = Vec.filled(PHASE_M_REP, 0.0, fx.Float32)
                fifo_scale_b_0 = fx.Float32(0)
                kiter = fx.Int32(kidx)
                for unroll_idx in range_constexpr(2):
                    tick = unroll_idx
                    tock = 1 - unroll_idx
                    ki = kiter + unroll_idx

                    # TL s0
                    lds_rd_At(tick, 0)
                    sa0 = lds_rd_scale_a(tick, 0, 0)
                    lds_rd_At(tick, 1, dest_frag_A_t1)
                    sa1 = lds_rd_scale_a(tick, 0, 1)
                    mfma_scaleB = load_scale_b(ki=ki)
                    if const_expr(split_wait):
                        async_copy_Bl(lds_idx=tick, ki=ki + 2)
                        # Br(k) for TR s0's read.
                        rocdl.s_waitcnt(vmcnt=9)
                    rocdl.sched_barrier(0)
                    begin_compute_phase()
                    fifo_scale_a_0, fifo_scale_b_0 = sa0, mfma_scaleB[0]
                    do_gemm(
                        frag_C_tr,
                        frag_B_l,
                        frag_A_t,
                        fifo_scale_a_1,
                        fifo_scale_b_1,
                        1,
                    )
                    end_compute_phase()

                    # TR s0
                    lds_rd_Br(tick)
                    async_copy_At(lds_idx=tick, ki=ki + 2)
                    async_copy_scale_a(lds_idx=tick, ki=ki + 2)
                    fifo_scale_a_1, fifo_scale_b_1 = sa0, mfma_scaleB[1]
                    begin_compute_phase()
                    do_gemm(
                        frag_C_tl,
                        frag_B_r,
                        frag_A_t,
                        fifo_scale_a_0,
                        fifo_scale_b_0,
                        0,
                    )
                    end_compute_phase()

                    # TL s1
                    if const_expr(not split_wait):
                        async_copy_Bl(lds_idx=tick, ki=ki + 2)
                    async_copy_Br(lds_idx=tick, ki=ki + 2)
                    if const_expr(split_wait):
                        # B0(k+1) for TR s1's read.
                        rocdl.s_waitcnt(vmcnt=12)
                    else:
                        rocdl.s_waitcnt(vmcnt=7)
                    fifo_scale_a_0, fifo_scale_b_0 = sa1, mfma_scaleB[0]
                    begin_compute_phase()
                    do_gemm(
                        frag_C_tr,
                        frag_B_l,
                        frag_A_t1,
                        fifo_scale_a_1,
                        fifo_scale_b_1,
                        0,
                    )
                    end_compute_phase()

                    # TR s1
                    lds_rd_Bl(lds_idx=tock)
                    if const_expr(split_wait):
                        # A(k+1), SA(k+1) for the next TL s0's reads.
                        rocdl.s_waitcnt(vmcnt=9)
                    fifo_scale_a_1, fifo_scale_b_1 = sa1, mfma_scaleB[1]
                    begin_compute_phase()
                    do_gemm(
                        frag_C_tl,
                        frag_B_r,
                        frag_A_t1,
                        fifo_scale_a_0,
                        fifo_scale_b_0,
                        1,
                    )
                    end_compute_phase()

            c_store_rsrc = rocdl.get_buffer_rsrc(fx.get_iter(C))
            # Drain the final TR[s1] partial.
            for m0 in range_constexpr(PHASE_M_REP):
                for n0 in range_constexpr(N_REP):
                    cs = frag_C_tr[None, n0, (M_SLICES - 1) * PHASE_M_REP + m0]
                    scale = Vec(fifo_scale_a_1)[m0] * fifo_scale_b_1
                    scale_vec = Vec.filled(4, scale, fx.Float32)
                    cs.store(fx.fma(frag_P[None, n0, m0].load(), scale_vec, cs.load()))
            if wave_id < 4:
                rocdl.s_barrier()
        else:
            rocdl.sched_barrier(0)
            async_copy_scale_a(lds_idx=0, ki=fx.Int32(0))
            rocdl.sched_barrier(0)
            async_copy_Bl(lds_idx=0, ki=0)
            rocdl.sched_barrier(0)
            async_copy_At(lds_idx=0, ki=0)
            rocdl.sched_barrier(0)
            async_copy_Br(lds_idx=0, ki=0)
            rocdl.sched_barrier(0)
            async_copy_Ab(lds_idx=0, ki=0)
            rocdl.sched_barrier(0)
            # Offset the two groups of four waves by one stage. The lower group
            # closes this unmatched barrier after the final FIFO drain.
            if wave_id >= 4:
                rocdl.s_barrier()
            frag_C_tl.fill(0)
            frag_C_tr.fill(0)
            frag_C_bl.fill(0)
            frag_C_br.fill(0)

            vm_load_cnt_a = 2
            vm_load_cnt_b = 2
            vm_load_cnt_scale_a = 1

            vmcnt = vm_load_cnt_a + vm_load_cnt_b
            rocdl.s_waitcnt(vmcnt=vmcnt)
            rocdl.s_barrier()

            rocdl.sched_barrier(0)
            async_copy_scale_a(lds_idx=1, ki=fx.Int32(1))
            rocdl.sched_barrier(0)
            async_copy_At(lds_idx=1, ki=1)
            rocdl.sched_barrier(0)
            async_copy_Bl(lds_idx=1, ki=1)
            rocdl.sched_barrier(0)
            async_copy_Br(lds_idx=1, ki=1)
            rocdl.sched_barrier(0)

            vmcnt = vm_load_cnt_a + vm_load_cnt_b * 2 + vm_load_cnt_scale_a
            rocdl.s_waitcnt(vmcnt=vmcnt)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

            lds_rd_Bl(0)

            frag_P.fill(0)
            # Register fragments are promoted to loop-carried SSA automatically;
            # FP8 register storage uses the compiler's integer representation.
            # Initialize the pending P scales once, then let range carry updates.
            fifo_scale_a_1 = Vec.filled(PHASE_M_REP, 0.0, fx.Float32)
            fifo_scale_b_1 = fx.Float32(0)

            for kidx in range(0, num_tiles, 2):
                fifo_scale_a_0 = Vec.filled(PHASE_M_REP, 0.0, fx.Float32)
                fifo_scale_b_0 = fx.Float32(0)
                kiter = fx.Int32(kidx)

                # one K128 tile k (repeat for both unroll_idx values).
                # Ahs = A[half h, M-slice s]; B0/B1 = left/right; SA = ScaleA.
                # t = tick (k%2), u = tock; operands use tile k unless noted.
                # Each DOT phase: 4 MFMA + 16 FMA retiring the previous frag_P.
                # LDS reads / AC below precede that phase's begin barrier.
                # | MFMA Phase | MFMA/DOT | DQ phase(VALU)   | LDS read (slot) | AC (slot,tile) / wait |
                # |-------|----------|-------------|-----------------|----------------------|
                # | TL s0 | A00*B0   | BR s1 (k-1) | A00, SA00 (t)   | A1 (u,k+1)           |
                # | TR s0 | A00*B1   | TL s0       | B1 (t)          | -                    |
                # | BL s0 | A10*B0   | TR s0       | A10, SA10 (t)   | B0 (t,k+2)           |
                # | BR s0 | A10*B1   | BL s0       | -               | B1 (t,k+2)           |
                # | TL s1 | A01*B0   | BR s0       | A01, SA01 (t)   | -                    |
                # | TR s1 | A01*B1   | TL s1       | -               | A0 (t,k+2)           |
                # | BL s1 | A11*B0   | TR s1       | A11, SA11 (t)   | vmcnt(6)             |
                # | BR s1 | A11*B1   | BL s1       | B0 (u,k+1)      | SA (t,k+2), before LR|
                # Every phase: LR/AC/wait -> lgkmcnt(0) -> s_barrier -> DOT -> s_barrier.
                # TL s0 also loads two ScaleB SGPRs (SMEM, not LDS/AC).
                # B0(k=0) is read in the prologue; the first DQ retires zero.
                # BR s1's pending partial is retired by the next TL s0, or the epilogue.

                for unroll_idx in range_constexpr(2):
                    tick = unroll_idx
                    tock = 1 - unroll_idx
                    ki = kiter + unroll_idx
                    for m_slice in range_constexpr(2):
                        lds_rd_At(tick, m_slice)
                        mfma_scaleA = lds_rd_scale_a(tick, 0, m_slice)
                        if const_expr(m_slice == 0):
                            mfma_scaleB = load_scale_b(ki=ki)
                            async_copy_Ab(lds_idx=tock, ki=ki + 1)
                        rocdl.sched_barrier(0)

                        begin_compute_phase()
                        fifo_scale_a_0, fifo_scale_b_0 = mfma_scaleA, mfma_scaleB[0]
                        do_gemm(
                            frag_C_br,
                            frag_B_l,
                            frag_A_t,
                            fifo_scale_a_1,
                            fifo_scale_b_1,
                            1 - m_slice,
                        )
                        end_compute_phase()

                        if const_expr(m_slice == 0):
                            lds_rd_Br(tick)
                        else:
                            async_copy_At(lds_idx=tick, ki=ki + 2)

                        fifo_scale_a_1, fifo_scale_b_1 = mfma_scaleA, mfma_scaleB[1]
                        begin_compute_phase()
                        do_gemm(
                            frag_C_tl,
                            frag_B_r,
                            frag_A_t,
                            fifo_scale_a_0,
                            fifo_scale_b_0,
                            m_slice,
                        )
                        end_compute_phase()

                        lds_rd_Ab(lds_idx=tick, m_slice=m_slice)
                        mfma_scaleA = lds_rd_scale_a(tick, 1, m_slice)
                        if const_expr(m_slice == 0):
                            # B survives in registers through slice1; its LDS
                            # slot is already free after slice0's reads.
                            async_copy_Bl(lds_idx=tick, ki=ki + 2)
                        else:
                            # Six k+2 A/B loads follow all k+1 loads; ScaleA(k+2)
                            # has not issued yet. W6 before BL[s1].begin lets
                            # L.BL[s1].end confirm every producer's completion.
                            rocdl.s_waitcnt(vmcnt=vm_load_cnt_a + vm_load_cnt_b * 2)

                        fifo_scale_a_0, fifo_scale_b_0 = mfma_scaleA, mfma_scaleB[0]
                        begin_compute_phase()
                        do_gemm(
                            frag_C_tr,
                            frag_B_l,
                            frag_A_t,
                            fifo_scale_a_1,
                            fifo_scale_b_1,
                            m_slice,
                        )
                        end_compute_phase()

                        if const_expr(m_slice == 0):
                            async_copy_Br(lds_idx=tick, ki=ki + 2)
                        else:
                            async_copy_scale_a(lds_idx=tick, ki=ki + 2)
                            lds_rd_Bl(lds_idx=tock)

                        fifo_scale_a_1, fifo_scale_b_1 = mfma_scaleA, mfma_scaleB[1]
                        begin_compute_phase()
                        do_gemm(
                            frag_C_bl,
                            frag_B_r,
                            frag_A_t,
                            fifo_scale_a_0,
                            fifo_scale_b_0,
                            m_slice,
                        )
                        end_compute_phase()

            c_store_rsrc = rocdl.get_buffer_rsrc(fx.get_iter(C))
            bC_tr = fx.flat_divide(C, (BLOCK_M, BLOCK_N))[None, None, 0, 1]
            bC_bl = fx.flat_divide(C, (BLOCK_M, BLOCK_N))[None, None, 1, 0]
            bC_br = fx.flat_divide(C, (BLOCK_M, BLOCK_N))[None, None, 1, 1]
            transposed_c_layout = fx.make_ordered_layout((BLOCK_N, BLOCK_M), (1, 0))
            bC_tr = fx.composition(bC_tr, transposed_c_layout)
            bC_bl = fx.composition(bC_bl, transposed_c_layout)
            bC_br = fx.composition(bC_br, transposed_c_layout)

            # Drain the final BR[s1] partial using the state retained by the loop.
            for m0 in range_constexpr(PHASE_M_REP):
                for n0 in range_constexpr(N_REP):
                    cs = frag_C_br[None, n0, (M_SLICES - 1) * PHASE_M_REP + m0]
                    scale = Vec(fifo_scale_a_1)[m0] * fifo_scale_b_1
                    scale_vec = Vec.filled(4, scale, fx.Float32)
                    cs.store(fx.fma(frag_P[None, n0, m0].load(), scale_vec, cs.load()))
            if wave_id < 4:
                rocdl.s_barrier()

        # ---- epilogue store ----
        out_dtype = argC.dtype
        assert out_dtype in (fx.BFloat16, fx.Float16)
        N_tail = N % TILE_N != 0
        if const_expr((permlane_epilogue or N_tail) and TILE_N % 256 == 0):
            # In physical C, lane_id % 16 selects a row within the MFMA tile;
            # lane_group selects four consecutive columns in that row.
            pair_type = ir.Type.parse("!llvm.struct<(i32, i32)>")
            lane_id = tid % 64
            wave_m = wave_id // 4
            wave_n = wave_id % 4
            lane_group = lane_id // 16
            fragment_mode_0_repeat = TILE_N // 128
            fragment_mode_1_repeat = BLOCK_M // 32

            def store_c_quadrant(c_frag, quadrant_m, quadrant_n):
                for row_repeat in range_constexpr(fragment_mode_1_repeat):
                    for col_repeat in range_constexpr(0, fragment_mode_0_repeat, 2):
                        acc_a = Vec(c_frag[None, col_repeat, row_repeat].load())
                        acc_b = Vec(c_frag[None, col_repeat + 1, row_repeat].load())
                        # These 4-column slices share a row but are 64 columns apart.
                        # Round to the output dtype, then pack low/high 16-bit pairs.
                        if const_expr(out_dtype == fx.BFloat16):
                            d0_a = rocdl.cvt_pk_bf16_f32(acc_a[0], acc_a[1])
                            d1_a = rocdl.cvt_pk_bf16_f32(acc_a[2], acc_a[3])
                            d0_b = rocdl.cvt_pk_bf16_f32(acc_b[0], acc_b[1])
                            d1_b = rocdl.cvt_pk_bf16_f32(acc_b[2], acc_b[3])
                        else:
                            packed_a = acc_a.to(fx.Float16).bitcast(fx.Int32)
                            packed_b = acc_b.to(fx.Float16).bitcast(fx.Int32)
                            d0_a, d1_a = packed_a[0].ir_value(), packed_a[1].ir_value()
                            d0_b, d1_b = packed_b[0].ir_value(), packed_b[1].ir_value()

                        # | lane | d0_a      | d1_a      | d0_b      | d1_b      |
                        # |------|-----------|-----------|-----------|-----------|
                        # |    0 | [b0,b1]   | [b2,b3]   | [b64,b65] | [b66,b67] |
                        # |   16 | [b4,b5]   | [b6,b7]   | [b68,b69] | [b70,b71] |
                        # |   32 | [b8,b9]   | [b10,b11] | [b72,b73] | [b74,b75] |
                        # |   48 | [b12,b13] | [b14,b15] | [b76,b77] | [b78,b79] |
                        # Swap a's odd 16-lane groups with b's even groups
                        # (partner lane = lane_id ^ 16); keep the other values.

                        swap0 = rocdl.permlane16_swap(
                            pair_type,
                            d0_a,
                            d0_b,
                            False,
                            False,
                        )
                        # | lane | swap0[0]  | d1_a      | swap0[1]  | d1_b      |
                        # |------|-----------|-----------|-----------|-----------|
                        # |    0 | [b0,b1]   | [b2,b3]   | [b4,b5]   | [b66,b67] |
                        # |   16 | [b64,b65] | [b6,b7]   | [b68,b69] | [b70,b71] |
                        # |   32 | [b8,b9]   | [b10,b11] | [b12,b13] | [b74,b75] |
                        # |   48 | [b72,b73] | [b14,b15] | [b76,b77] | [b78,b79] |
                        swap1 = rocdl.permlane16_swap(
                            pair_type,
                            d1_a,
                            d1_b,
                            False,
                            False,
                        )
                        # | lane | swap0[0]  | swap1[0]  | swap0[1]  | swap1[1]  | columns |
                        # |------|-----------|-----------|-----------|-----------|---------|
                        # |    0 | [b0,b1]   | [b2,b3]   | [b4,b5]   | [b6,b7]   | N0-N7   |
                        # |   16 | [b64,b65] | [b66,b67] | [b68,b69] | [b70,b71] | N64-N71 |
                        # |   32 | [b8,b9]   | [b10,b11] | [b12,b13] | [b14,b15] | N8-N15  |
                        # |   48 | [b72,b73] | [b74,b75] | [b76,b77] | [b78,b79] | N72-N79 |
                        # repack swap0[0] , swap1[0] , swap0[1]  | swap1[1]
                        packed = Vec.from_elements(
                            [
                                fx.Int32(_llvm.extractvalue(T.i32, swap0, [0])),
                                fx.Int32(_llvm.extractvalue(T.i32, swap1, [0])),
                                fx.Int32(_llvm.extractvalue(T.i32, swap0, [1])),
                                fx.Int32(_llvm.extractvalue(T.i32, swap1, [1])),
                            ],
                            fx.Int32,
                        )
                        row = (
                            quadrant_m * BLOCK_M
                            + row_repeat * 32
                            + wave_m * 16
                            + lane_id % 16
                        )
                        # Groups 0/1/2/3 now start at columns 0/64/8/72,
                        # relative to the quadrant/repeat/wave N base.
                        col = (
                            quadrant_n * (TILE_N // 2)
                            + col_repeat * 64
                            + lane_group % 2 * 64
                            + wave_n * 16
                            + lane_group // 2 * 8
                        )
                        byte_offset = (row * N + col) * 2
                        if const_expr(N_tail):
                            # N % 8 == 0: each eight-element store is fully in or out.
                            byte_offset = (col < b_rows_left).select(
                                byte_offset, fx.Int32(0x7FFFFFFF)
                            )
                        # vector<4xi32> -> buffer_store_dwordx4:
                        # one 16-byte store per lane to C[row, col:col+8].
                        rocdl.raw_ptr_buffer_store(
                            packed.ir_value(),
                            c_store_rsrc,
                            byte_offset.ir_value(),
                            fx.Int32(0).ir_value(),
                            aux=ir.IntegerAttr.get(T.i32, 0),
                        )

            store_c_quadrant(frag_C_tl, 0, 0)
            store_c_quadrant(frag_C_tr, 0, 1)
            if const_expr(NA == 2):
                store_c_quadrant(frag_C_bl, 1, 0)
                store_c_quadrant(frag_C_br, 1, 1)
        else:
            assert (
                N % TILE_N == 0
            ), "N must be a multiple of TILE_N for permlane_epilogue=False, not supported for now"
            c_frag_out = fx.make_fragment_like(frag_C_tl, dtype=out_dtype)
            store_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), out_dtype)
            store_thr = fx.make_tiled_copy_C(store_atom, tiled_mma).get_slice(tid)

            def store_c_quadrant(c_frag, bC):
                c_frag_out.store(c_frag.load().to(out_dtype))
                fx.copy(
                    store_atom, store_thr.retile(c_frag_out), store_thr.partition_D(bC)
                )

            store_c_quadrant(frag_C_tl, bC_tl)
            store_c_quadrant(frag_C_tr, bC_tr)
            store_c_quadrant(frag_C_bl, bC_bl)
            store_c_quadrant(frag_C_br, bC_br)

    @flyc.jit
    def launch_gemm(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        scaleA: fx.Tensor,
        scaleB: fx.Tensor,
        M: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        value_attrs = {"llvm.passthrough": [["target-features", "-packed-fp32-ops"]]}
        gemm_kernel(A, B, C, scaleA, scaleB, M, value_attrs=value_attrs).launch(
            grid=(ceildiv(M, TILE_M) * ceildiv(N, TILE_N), 1, 1),
            block=(512, 1, 1),
            stream=stream,
        )

    return launch_gemm


# 3072 = 2^10 * 3: only a tile width with a factor of 3 fills the 256 CUs in one
# round.  (BM, remap, TM, TN, NBUF, SCHED, BN, ROT) of _compile_large; driver-clock
# us (L2 flushed) against the previous route in ():
#   m=256 : 32x96  4 waves             14.18 (sk2 64x64 15.06)
#   m=512 : 64x96  4 waves, K rotation 19.52 (64x128 8 waves 20.42; unrotated 20.10)
#   m=1024: 128x96 4 waves, K rotation 25.27 (128x128 8 waves 29.33; unrotated 26.69)
#   m=2048: 128x192 8 waves            38.16 (8-wave ping-pong 128x256 40.06;
#           rotated 39.46, NBUF 4 38.96, NBUF 2 45.4)
# Losers: 16x96 at m=128 13.8-16.2 (sk2 11.29), at m=64 15.9 (8.67); 64x192 at
# m=1024 27.8; 32x192 at m=512 31.0.
_L96_CFG = {
    256: (32, False, 1, 3, 5, 8, 96, 0),
    512: (64, False, 2, 3, 5, 8, 96, 1),
    1024: (128, False, 4, 3, 3, 1, 96, 1),
    2048: (128, False, 2, 6, 3, 1, 192, 0),
}


@functools.lru_cache(maxsize=None)
def _build(M):
    lcfg = _pick_large_config(M) if M >= _LARGE_MIN_M else None
    if M in _L96_CFG and _large_cfg_ok(M, _L96_CFG[M][:6], _L96_CFG[M][6]):
        exe = _compile_large(M, *_L96_CFG[M])
    elif M in _W8_MS:
        return _build_w8(M)
    elif 256 <= M < 512 and M % 32 == 0 and _sk2_cfg_ok(M, _SK2_CFG):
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


# M -> (TILE_M, GROUP_SIZE_M, split_wait) of the 8-wave ping-pong kernel.
_W8_CFG = {
    2048: (128, 8, True),
    4096: (256, 4, False),
    8192: (256, 4, False),
    16384: (256, 4, False),
}
_W8_MS = frozenset(_W8_CFG)


def _build_w8(M):
    tile_m, group_m, split_wait = _W8_CFG[M]
    if tile_m == 256:
        exe = compile_gemm_fp8_8wave(256, 256, 128, _N, _K, preshuffle_b=True)
    else:
        exe = compile_gemm_fp8_8wave(
            tile_m,
            256,
            128,
            _N,
            _K,
            preshuffle_b=True,
            group_m=group_m,
            split_wait=split_wait,
        )
    exe.compile_hints["opt_level"] = 2
    state = {"cf": None}

    def launch(a, b, a_scale, b_scale, out):
        args = (
            a.view(torch.int8),
            b.view(torch.int8),
            out,
            a_scale.t(),
            b_scale,
            M,
            fx.Stream(torch.cuda.current_stream(device=a.device)),
        )
        cf = state["cf"]
        if cf is None:
            cf = flyc.compile(exe, *args)
            state["cf"] = cf
        else:
            cf(*args)

    return launch


def run(*, a, b, a_scale, b_scale, scale_major_mode, trans_b, operand_format, bias, out_dtype, out):
    """Write the block-scaled fp8 product of ``a`` and the preshuffled ``b`` into ``out`` (bf16)."""
    _build(int(a.shape[0]))(a, b, a_scale, b_scale, out)
