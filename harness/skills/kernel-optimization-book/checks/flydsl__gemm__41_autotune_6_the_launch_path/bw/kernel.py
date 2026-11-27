"""FlyDSL port of `gemm_a8w8_blockwise_scaled_blk128x128_nt_obfloat16_bshuf16x16_asraw_n4096_k1024`.

Block-scaled FP8 GEMM (gfx950):
    out[i, j] = sum_kb  S_a[i, kb] * S_b[j // 128, kb] * sum_{r in kb} a[i, r] * W[j, r]
with W the AITER shuffle_weight(16x16) preshuffled weight and S_a stored in the
"raw" (column-major payload) layout: a_scale_flat[kb * M + i] == S_a[i, kb].

Structure (derived from the FlyDSL preshuffle GEMM for gfx950):
  * A tile: global -> regs -> XOR-swizzled LDS (2-stage ping-pong), LDS -> regs.
  * B tile: preshuffled layout loaded straight global -> regs (double buffered).
  * MFMA 16x16x128 fp8: one MFMA per 128-wide K scale block, computed into a
    zeroed partial accumulator, then folded into the fp32 accumulator with the
    per-(row, k-block) * per-(n-block, k-block) scale (FMA).
  * Small-M specializations split the eight scaled K blocks across waves and
    reduce FP32 partials in LDS; M=4/8 uses contiguous four-column fragments.
  * M=256 stages A with asynchronous buffer-to-LDS DMA.
  * Epilogue: fp32 -> bf16, buffer store bounded by M.
"""

import functools

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import fly as _fly
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_dialect
from flydsl._mlir.dialects import vector as _vector
from flydsl._mlir.extras import types as T
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import BFloat16, Float8E4M3FN, Float32, as_ir_value
from flydsl.expr.typing import Vector as Vec


N_CONST = 4096
K_CONST = 1024
SCALE_BLK = 128
M_MAX = 65536


# ── minimal buffer-load helpers (raw ROCDL buffer resource) ─────────────────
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
    return _unwrap(std_arith.ConstantOp(T.i32(), ir.IntegerAttr.get(T.i32(), v)).result)


def _make_rsrc(tensor, num_records_bytes=None):
    raw = _unwrap(tensor)
    base_ptr = _fly.extract_aligned_pointer_as_index(ir.Type.parse("!llvm.ptr"), raw)
    flags = _i32c((7 << 12) | (4 << 15))  # CDNA V# flags
    stride = _unwrap(std_arith.ConstantOp(T.i16(), ir.IntegerAttr.get(T.i16(), 0)).result)
    if num_records_bytes is None:
        nrec = _unwrap(std_arith.ConstantOp(T.i64(), ir.IntegerAttr.get(T.i64(), 0xFFFFFFFF)).result)
    else:
        nrec = _unwrap(num_records_bytes)
    return _rocdl_dialect.MakeBufferRsrcOp(
        ir.Type.parse("!llvm.ptr<8>"), base_ptr, stride, nrec, flags
    ).result


def _buffer_load_f32(rsrc, elem_offset, vec_width):
    off = _unwrap(elem_offset)
    if not isinstance(off.type, ir.IntegerType):
        off = _unwrap(std_arith.IndexCastOp(T.i32(), off).result)
    off = _unwrap(std_arith.MulIOp(off, _i32c(4)).result)
    rtype = T.f32() if vec_width == 1 else ir.VectorType.get([vec_width], T.f32())
    return _rocdl_dialect.RawPtrBufferLoadOp(rtype, rsrc, off, _i32c(0)).result


@functools.lru_cache(maxsize=64)
def _compile_blockscale_gemm(*, tile_m: int, tile_n: int, tile_k: int, enable_scheduler: bool = True, use_dma: bool = False, scale_schedule: bool = False, swizzle_shift: int = 4):
    N = N_CONST
    K = K_CONST
    elem_bytes = 1
    layout_elem = Float8E4M3FN
    out_elem_cls = BFloat16
    sk = K // SCALE_BLK

    assert tile_k % SCALE_BLK == 0 and K % tile_k == 0
    assert SCALE_BLK % tile_n == 0 or tile_n % SCALE_BLK == 0

    tile_K_perm = 128
    k_iters = tile_k // tile_K_perm
    num_tiles = K // tile_k
    m_repeat = tile_m // 16
    num_waves = 4
    n_per_wave = tile_n // num_waves
    num_acc_n = n_per_wave // 16
    acc_size = m_repeat * num_acc_n * 4

    total_threads = 256
    a_load_bytes = 16
    bytes_per_thread_a = (tile_m * tile_k * elem_bytes) // total_threads
    num_a_loads = bytes_per_thread_a // a_load_bytes
    assert num_a_loads >= 1
    num_b_loads = (tile_n * tile_k * elem_bytes) // total_threads // 16
    num_ds_load = (tile_m * tile_k * elem_bytes) // 64 // 16
    num_gmem_loads = num_a_loads + num_b_loads
    # Count each independently scaled K sub-block in the selected schedules.
    if tile_k == 128 or scale_schedule:
        num_gmem_loads += k_iters * (m_repeat + max(1, tile_n // SCALE_BLK))
    num_a_writes = 0 if use_dma else num_a_loads
    dsrd_preload, dvmem_preload = (2, 4 if scale_schedule else 2)

    a_lds_elems = tile_m * tile_k

    @fx.struct
    class SharedStorage:
        a0: fx.Array[layout_elem, a_lds_elems, 16]
        a1: fx.Array[layout_elem, a_lds_elems, 16]

    @flyc.kernel
    def kernel_gemm(
        arg_c: fx.Tensor,
        arg_a: fx.Tensor,
        arg_b: fx.Tensor,
        arg_scale_a: fx.Tensor,
        arg_scale_b: fx.Tensor,
        i32_m: fx.Int32,
        tiled_mma_arg: fx.TiledMma,
        tiled_copy_g2s: fx.TiledCopy,
    ):
        tid = fx.thread_idx.x
        bid_x, bid_y, bid_z = fx.block_idx

        _scale_atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, layout_elem))
        tiled_mma = fx.make_tiled_mma(
            _scale_atom,
            fx.make_layout((1, 4, 1), (0, 1, 0)),
            fx.make_tile(None, None, fx.make_layout((32, 4), (1, 32))),
        )

        gA = fx.rocdl.make_buffer_tensor(
            arg_a,
            max_size=False,
            num_records_bytes=fx.Int64(i32_m) * fx.Int64(K) * fx.Int64(elem_bytes),
        )
        gB = fx.rocdl.make_buffer_tensor(arg_b)
        gC = fx.rocdl.make_buffer_tensor(
            arg_c,
            max_size=False,
            num_records_bytes=fx.Int64(i32_m) * fx.Int64(N) * fx.Int64(2),
        )

        tA = fx.flat_divide(gA, fx.make_tile(tile_m, tile_k))[None, None, bid_x, None]
        tB = fx.flat_divide(gB, fx.make_tile(tile_n, tile_k))[None, None, bid_y, None]
        tC = fx.flat_divide(gC, fx.make_tile(tile_m, tile_n))[None, None, bid_x, bid_y]

        buf_copy = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), layout_elem)
        uni_copy = fx.make_copy_atom(fx.UniversalCopy128b(), layout_elem)

        thr_mma = tiled_mma.thr_slice(tid)
        thr_g2s = tiled_copy_g2s.get_slice(tid)
        thr_s2r = fx.make_tiled_copy_A(buf_copy, tiled_mma).get_slice(tid)
        thr_g2r_B = fx.make_tiled_copy_B(buf_copy, tiled_mma).get_slice(tid)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        # Sixteen 16-byte chunks cover gfx950's 64 four-byte LDS banks.
        swz_bits = 4
        swz = fx.SwizzleType.get(swz_bits, 4, swizzle_shift)

        def _make_sA(arr):
            return fx.make_view(
                arr.ptr,
                fx.make_composed_layout(
                    fx.static(swz),
                    fx.make_ordered_layout((tile_m, tile_k), (1, 0)),
                ),
            )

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
            for _ in range(2)
        ]
        frag_C = thr_mma.make_fragment_C(tC)
        frag_P = thr_mma.make_fragment_C(tC)
        frag_A_retile = thr_s2r.retile(frag_A)
        frag_B_retile_stages = [thr_g2r_B.retile(b) for b in frag_B_stages]
        if const_expr(use_dma):
            dma_atom = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), 128)
            gA_flat = fx.rocdl.make_buffer_tensor(fx.Tensor(fx.make_view(
                fx.get_iter(arg_a), fx.make_layout(M_MAX * K, 1))),
                max_size=False, num_records_bytes=fx.Int64(i32_m) * fx.Int64(K))
            gA_div = fx.logical_divide(gA_flat, fx.make_layout(1, 1))
            sA_ptrs = [fx.recast_iter(fx.Int8, arr.ptr) for arr in (lds.a0, lds.a1)]
            def dma_a_to_lds(k_tile, stage):
                wave_off = rocdl.readfirstlane(fx.Int32.ir_type, (tid // 64) * 1024)
                for step in range_constexpr(num_a_loads):
                    pos = step * 4096 + tid * 16
                    # Invert the self-inverse LDS XOR layout at each DMA destination.
                    logical = pos ^ (((pos >> 8) & 15) << 4)
                    off = (bid_x * tile_m + logical // tile_k) * K + k_tile * tile_k + logical % tile_k
                    src = fx.slice(gA_div, (None, fx.Int32(off)))
                    dst = fx.make_view(fx.add_offset(sA_ptrs[stage], fx.make_int_tuple(wave_off + step * 4096)), fx.make_layout(1, 1))
                    fx.copy(dma_atom, src, dst)
                rocdl.asyncmark()
        buf_copy_out = fx.make_copy_atom(fx.rocdl.BufferCopy16b(0), out_elem_cls)
        thr_r2g_C = fx.make_tiled_copy_C(buf_copy_out, tiled_mma).get_slice(tid)
        pC_g = thr_r2g_C.partition_S(tC)
        frag_C_out = fx.make_fragment_like(frag_C, out_elem_cls.ir_type)
        frag_C_retile = thr_r2g_C.retile(frag_C_out)

        # ── scale operands ────────────────────────────────────────────
        bx_m = bid_x * tile_m
        by_n = bid_y * tile_n
        wave_id = gpu.thread_id("x") // 64
        lane_id = gpu.thread_id("x") % 64
        lane_div_16 = lane_id // 16
        sa_rsrc = _make_rsrc(
            arg_scale_a,
            num_records_bytes=fx.Int64(i32_m) * fx.Int64(sk * 4),
        )
        sb_rsrc = _make_rsrc(arg_scale_b)

        def load_scales(kb):
            """kb: runtime K-block index. Returns (sa[mi] vec4, sb[ni])."""
            sa = [
                Vec(
                    _buffer_load_f32(
                        sa_rsrc,
                        fx.Int32(kb * i32_m + bx_m + mi * 16 + lane_div_16 * 4),
                        4,
                    )
                )
                for mi in range_constexpr(m_repeat)
            ]
            sb = []
            for ni in range_constexpr(num_acc_n):
                if const_expr(tile_n <= SCALE_BLK):
                    nb = by_n // SCALE_BLK
                else:
                    nb = (by_n + (ni * num_waves + wave_id) * 16) // SCALE_BLK
                sb.append(fx.Float32(_buffer_load_f32(sb_rsrc, fx.Int32(nb * sk + kb), 1)))
            return sa, sb

        acc_zero = Vec.filled(acc_size, 0.0, Float32)

        def build_scheduler(numer: int, denom: int):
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
            dswr_tail = num_a_writes
            dstr_advance = 2
            if const_expr(dswr_tail > mfma_total):
                dswr_tail = mfma_total
            dsrd_preload_eff = min(int(dsrd_preload), num_ds_load)
            dvmem_preload_eff = min(int(dvmem_preload), num_gmem_loads)
            vmem_remaining = num_gmem_loads - dvmem_preload_eff
            dsrd_remaining = num_ds_load - dsrd_preload_eff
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
                rocdl.sched_mfma(1)
                n_dsrd = dsrd_schedule[mfma_idx]
                if const_expr(n_dsrd and (idx_ds_read < num_ds_load)):
                    if const_expr(idx_ds_read + n_dsrd > num_ds_load):
                        n_dsrd = num_ds_load - idx_ds_read
                    if const_expr(n_dsrd):
                        rocdl.sched_dsrd(n_dsrd)
                        idx_ds_read += n_dsrd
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
            if const_expr(idx_ds_write < num_a_writes):
                rocdl.sched_dswr(num_a_writes - idx_ds_write)
            rocdl.sched_barrier(0)

        def mma_kloop(a_stage, cur_frag_B, scales):
            for ki in range_constexpr(k_iters):
                sa, sb = scales[ki]
                fx.copy(
                    uni_copy,
                    pA_s2r_stages[a_stage][None, None, ki],
                    frag_A_retile[None, None, ki],
                )
                if const_expr(tile_k == 128):
                    # Tie unchanged A registers to the completed scaled sum.
                    # The empty tied-output operation preserves every A bit and
                    # prevents later partials from moving across the scale update.
                    previous = Vec(frag_C.load())
                    a_values = _unwrap(frag_A[None, None, ki].load())
                    a_words = _vector.bitcast(ir.VectorType.get([m_repeat * 8], T.i32()), a_values)
                    dependency_args = [a_words] + [as_ir_value(previous[p]) for p in range_constexpr(acc_size)]
                    ready_a = _llvm.inline_asm(
                        a_words.type, dependency_args, "",
                        "=v,0," + ",".join(["v"] * acc_size), has_side_effects=False,
                    )
                    frag_A[None, None, ki].store(Vec(_vector.bitcast(a_values.type, ready_a)))
                frag_P.store(acc_zero)
                fx.gemm(
                    tiled_mma,
                    frag_P,
                    frag_A[None, None, ki],
                    cur_frag_B[None, None, ki],
                    frag_P,
                )
                pv = Vec(frag_P.load())
                cv = Vec(frag_C.load())
                svals = []
                for ni in range_constexpr(num_acc_n):
                    for mi in range_constexpr(m_repeat):
                        for ii in range_constexpr(4):
                            svals.append(sa[mi][ii] * sb[ni])
                elems = []
                for p in range_constexpr(acc_size):
                    elems.append(as_ir_value(fx.fma(pv[p], svals[p], cv[p])))
                frag_C.store(
                    Vec(_vector.from_elements(ir.VectorType.get([acc_size], T.f32()), elems))
                )

        def pipeline_2stage(read_stage, cur_k, next_k_val=None, read_next=True):
            write_stage = read_stage ^ 1
            cur_frag_B = frag_B_stages[read_stage]
            do_next = read_next and next_k_val is not None
            # Scale loads are issued BEFORE the next-tile prefetch so waiting on
            # them (in-order vmcnt) does not also drain the A/B prefetch.
            scales = [load_scales(cur_k * k_iters + ki) for ki in range_constexpr(k_iters)]
            if const_expr(do_next):
                if const_expr(use_dma):
                    dma_a_to_lds(next_k_val, write_stage)
                else:
                    fx.copy(buf_copy, pA_g[None, None, None, next_k_val], frag_copy_A)
                fx.copy(
                    buf_copy,
                    pB_g[None, None, None, next_k_val],
                    frag_B_retile_stages[write_stage],
                )
            mma_kloop(read_stage, cur_frag_B, scales)
            if const_expr(do_next and not use_dma):
                fx.copy(uni_copy, frag_copy_A, pA_s_stages[write_stage][None, None, None])
            if const_expr(enable_scheduler):
                hot_loop_scheduler()
            if const_expr(do_next):
                if const_expr(use_dma):
                    rocdl.wait_asyncmark(0)
                gpu.barrier()

        # ── Prologue ──────────────────────────────────────────────
        k0 = fx.Int32(0)
        if const_expr(use_dma):
            dma_a_to_lds(k0, 0)
        else:
            fx.copy(buf_copy, pA_g[None, None, None, k0], frag_copy_A)
        fx.copy(buf_copy, pB_g[None, None, None, k0], frag_B_retile_stages[0])
        frag_C.store(acc_zero)
        if const_expr(use_dma):
            rocdl.wait_asyncmark(0)
        else:
            fx.copy(uni_copy, frag_copy_A, pA_s_stages[0][None, None, None])
        gpu.barrier()
        rocdl.sched_barrier(0)

        is_odd_tiles = (num_tiles % 2) == 1
        tail = 1 if is_odd_tiles else 2
        loop_end = (num_tiles - tail) // 2

        def two_tiles(k_base):
            pipeline_2stage(read_stage=0, cur_k=k_base, next_k_val=k_base + fx.Int32(1))
            pipeline_2stage(
                read_stage=1, cur_k=k_base + fx.Int32(1), next_k_val=k_base + fx.Int32(2)
            )

        if const_expr(loop_end > 0):
            for iv, state in range(0, loop_end, 1, init=[frag_C.load()]):
                frag_C.store(state[0])
                two_tiles(fx.Int32(iv * 2))
                results = yield [frag_C.load()]
            frag_C.store(results)
        k_tail0 = num_tiles - tail
        for j in range_constexpr(tail - 1):
            pipeline_2stage(
                read_stage=(k_tail0 + j) % 2,
                cur_k=fx.Int32(k_tail0 + j),
                next_k_val=fx.Int32(k_tail0 + j + 1),
            )
        pipeline_2stage(
            read_stage=(num_tiles - 1) % 2, cur_k=fx.Int32(num_tiles - 1), read_next=False
        )

        # ── Epilogue ─────────────────────────────────────────────
        frag_C_out.store(Vec(frag_C.load()).to(out_elem_cls))
        fx.copy(buf_copy_out, frag_C_retile, pC_g)

    @flyc.jit
    def launch_gemm(
        arg_c: fx.Tensor,
        arg_a: fx.Tensor,
        arg_b: fx.Tensor,
        arg_scale_a: fx.Tensor,
        arg_scale_b: fx.Tensor,
        i32_m: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, layout_elem))
        k_perm = fx.make_layout((8, 4, 2), (1, 16, 8))
        tiled_mma = fx.make_tiled_mma(
            mma_atom,
            fx.make_layout((1, 4, 1), (0, 1, 0)),
            fx.make_tile(None, None, k_perm),
        )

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
        k_bytes_b = K * elem_bytes
        n0 = N // 16
        k0 = k_bytes_b // 64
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

        gx = (i32_m + (tile_m - 1)) // tile_m
        gy = N // tile_n

        kernel_gemm(
            arg_c_2d,
            arg_a_2d,
            preshuffle_B,
            arg_scale_a,
            arg_scale_b,
            i32_m,
            tiled_mma,
            tiled_copy_g2s,
        ).launch(
            grid=(gx, gy, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    return launch_gemm


@functools.lru_cache(maxsize=8)
def _compile_wave_splitk_gemm(split_k: int = 8, transpose_c: bool = False):
    # Eight independently scaled K blocks run concurrently within a workgroup.
    # Their FP32 partials are reduced in LDS, keeping the operation one launch.
    @fx.struct
    class SplitStorage:
        partials: fx.Array[Float32, split_k * 256, 16]

    @flyc.kernel
    def kernel_splitk(
        arg_c: fx.Tensor, arg_a: fx.Tensor, arg_b: fx.Tensor,
        arg_scale_a: fx.Tensor, arg_scale_b: fx.Tensor, i32_m: fx.Int32,
    ):
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = tid // 64
        bx, by, bz = fx.block_idx
        atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, Float8E4M3FN))
        mma = fx.make_tiled_mma(
            atom, fx.make_layout((1, 1, 1), (0, 0, 0)),
            fx.make_tile(None, None, fx.make_layout((32, 4), (1, 32))),
        )
        gA = fx.rocdl.make_buffer_tensor(
            arg_a, max_size=False, num_records_bytes=fx.Int64(i32_m) * fx.Int64(1024),
        )
        gB = fx.rocdl.make_buffer_tensor(arg_b)
        gC = fx.rocdl.make_buffer_tensor(
            arg_c, max_size=False, num_records_bytes=fx.Int64(i32_m) * fx.Int64(8192),
        )
        if const_expr(transpose_c):
            tC = fx.flat_divide(gC, fx.make_tile(16, 16))[None, None, by, bx]
        else:
            tC = fx.flat_divide(gC, fx.make_tile(16, 16))[None, None, bx, by]
        thr = mma.thr_slice(lane)
        copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), Float8E4M3FN)
        if const_expr(transpose_c):
            copy_a = fx.make_tiled_copy_B(copy_atom, mma).get_slice(lane)
            copy_b = fx.make_tiled_copy_A(copy_atom, mma).get_slice(lane)
        else:
            copy_a = fx.make_tiled_copy_A(copy_atom, mma).get_slice(lane)
            copy_b = fx.make_tiled_copy_B(copy_atom, mma).get_slice(lane)
        fc = thr.make_fragment_C(tC)
        total = Vec.filled(4, 0.0, Float32)
        sa_rsrc = _make_rsrc(arg_scale_a, num_records_bytes=fx.Int64(i32_m) * fx.Int64(32))
        sb_rsrc = _make_rsrc(arg_scale_b)
        for chunk in range_constexpr(8 // split_k):
            kb = wave + chunk * split_k
            tA = fx.flat_divide(gA, fx.make_tile(16, 128))[None, None, bx, kb]
            tB = fx.flat_divide(gB, fx.make_tile(16, 128))[None, None, by, kb]
            fa = fx.make_fragment_like(thr.partition_B(tA) if transpose_c else thr.partition_A(tA), Float8E4M3FN.ir_type)
            fb = fx.make_fragment_like(thr.partition_A(tB) if transpose_c else thr.partition_B(tB), Float8E4M3FN.ir_type)
            fx.copy(copy_atom, copy_a.partition_S(tA), copy_a.retile(fa))
            fx.copy(copy_atom, copy_b.partition_S(tB), copy_b.retile(fb))
            fc.store(Vec.filled(4, 0.0, Float32))
            fx.gemm(mma, fc, fb if transpose_c else fa, fa if transpose_c else fb, fc)
            if const_expr(transpose_c):
                sa = fx.Float32(_buffer_load_f32(sa_rsrc, fx.Int32(kb * i32_m + bx * 16 + lane % 16), 1))
            else:
                sa = Vec(_buffer_load_f32(sa_rsrc, fx.Int32(kb * i32_m + bx * 16 + (lane // 16) * 4), 4))
            sb = fx.Float32(_buffer_load_f32(sb_rsrc, fx.Int32((by // 8) * 8 + kb), 1))
            pv = Vec(fc.load())
            parts = [as_ir_value(fx.fma(pv[i], (sa if transpose_c else sa[i]) * sb, total[i])) for i in range_constexpr(4)]
            total = Vec(_vector.from_elements(ir.VectorType.get([4], T.f32()), parts))
        lds = fx.SharedAllocator().allocate(SplitStorage).peek()
        p = fx.make_view(fx.add_offset(lds.partials.ptr, fx.make_int_tuple(wave * 256 + lane * 4)), fx.make_layout(4, 1))
        p.store(total)
        gpu.barrier()
        if wave == 0:
            sums = Vec.filled(4, 0.0, Float32)
            for kb in range_constexpr(split_k):
                q = fx.make_view(fx.add_offset(lds.partials.ptr, fx.make_int_tuple(kb * 256 + lane * 4)), fx.make_layout(4, 1))
                sums = sums + Vec(q.load())
            out_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0) if transpose_c else fx.rocdl.BufferCopy16b(0), BFloat16)
            copy_c = fx.make_tiled_copy_C(out_atom, mma).get_slice(lane)
            out = fx.make_fragment_like(fc, BFloat16.ir_type)
            out.store(sums.to(BFloat16))
            fx.copy(out_atom, copy_c.retile(out), copy_c.partition_S(tC))

    @flyc.jit
    def launch_splitk(
        arg_c: fx.Tensor, arg_a: fx.Tensor, arg_b: fx.Tensor,
        arg_scale_a: fx.Tensor, arg_scale_b: fx.Tensor,
        i32_m: fx.Int32, stream: fx.Stream,
    ):
        a2 = fx.Tensor(fx.make_view(fx.get_iter(arg_a), fx.make_layout((M_MAX, 1024), (1024, 1))))
        c2 = fx.Tensor(fx.make_view(fx.get_iter(arg_c), fx.make_layout((4096, M_MAX), (1, 4096)) if transpose_c else fx.make_layout((M_MAX, 4096), (4096, 1))))
        b2 = fx.Tensor(fx.make_view(fx.get_iter(arg_b), fx.make_layout(
            ((16, 256), (16, 4, 16)), ((16, 16384), (1, 256, 1024)),
        )))
        kernel_splitk(c2, a2, b2, arg_scale_a, arg_scale_b, i32_m).launch(
            grid=((i32_m + 15) // 16, 256, 1), block=(split_k * 64, 1, 1), stream=stream,
        )
    return launch_splitk


def _select_tiles(m):
    # (tile_m, tile_n, tile_k) per M, chosen by single-replay latency sweeps.
    if m <= 32:
        return 16, 64, 256
    if m <= 128:
        return 16, 128, 256
    if m <= 256:
        return 32, 128, 256
    if m <= 512:
        return 64, 128, 256
    return 64, 256, 128


def build_gemm_a8w8_blockwise_scaled_blk128x128_nt_obfloat16_bshuf16x16_asraw_n4096_k1024_module(
    *, m, n=4096, k=1024, sn=32, sk=8
):
    assert n == N_CONST and k == K_CONST and sn == N_CONST // 128 and sk == K_CONST // 128
    tile_m, tile_n, tile_k = _select_tiles(m)
    if m in (4, 8, 16):
        exe = _compile_wave_splitk_gemm(transpose_c=(m in (4, 8)))
    else:
        exe = _compile_blockscale_gemm(
            tile_m=tile_m, tile_n=tile_n, tile_k=tile_k, use_dma=(m == 256),
            scale_schedule=(m in (128, 512)),
            swizzle_shift=(3 if m == 4096 else 4),
        )
    state = {"cf": None}

    def _run(out, a, b, a_scale, b_scale):
        args = (
            out.view(-1),
            a.view(torch.int8).view(-1),
            b.view(torch.int8).view(-1),
            a_scale.view(-1),
            b_scale.view(-1),
            m,
            fx.Stream(torch.cuda.current_stream()),
        )
        cf = state["cf"]
        if cf is None:
            state["cf"] = flyc.compile(exe, *args)
        elif not _dispatch_mode(state, exe, args):
            cf(*args)

    # Compile (and execute once) at build time on scratch tensors so the timed
    # launch path is a pure cached dispatch.
    dev = torch.device("cuda", torch.cuda.current_device())
    _a = torch.zeros((m, k), dtype=torch.int8, device=dev).view(torch.float8_e4m3fn)
    _b = torch.zeros((n, k), dtype=torch.int8, device=dev).view(torch.float8_e4m3fn)
    _sa = torch.zeros((m, sk), dtype=torch.float32, device=dev)
    _sb = torch.zeros((sn, sk), dtype=torch.float32, device=dev)
    _o = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    _run(_o, _a, _b, _sa, _sb)
    torch.cuda.synchronize()

    def launch(a, b, a_scale, b_scale, out):
        _run(out, a, b, a_scale, b_scale)

    return launch


def build_gemm_a8w8_blockwise_scaled_blk128x128_nt_e42cc9_module(*, m, n=4096, k=1024, sn=32, sk=8):
    return build_gemm_a8w8_blockwise_scaled_blk128x128_nt_obfloat16_bshuf16x16_asraw_n4096_k1024_module(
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
_AKLR_CONST_AXES = {'n': 4096, 'k': 1024, 'sn': 32, 'sk': 8}


@_aklr_functools.lru_cache(maxsize=None)
def _aklr_launch(axes):
    return build_gemm_a8w8_blockwise_scaled_blk128x128_nt_obfloat16_bshuf16x16_asraw_n4096_k1024_module(**dict(axes))


def run(*, a, b, a_scale, b_scale, scale_major_mode, trans_b, operand_format, bias, out_dtype, out):
    """Compute gemm_a8w8_blockwise_scaled_blk128x128_nt_obfloat16_bshuf16x16_asraw_n4096_k1024 into ``out``.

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
