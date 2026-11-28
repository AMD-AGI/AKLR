"""Per-token fp8 GEMM on a preshuffled B (N=6288, K=7168), out = (a * a_scale) @ (b * b_scale).T, bf16.

Small M runs this file's own 4-wave preshuffle GEMM (FlyDSL): a 128-wide N tile, a tile height chosen so the grid
is about one full round of workgroups, A streamed into LDS by DMA (a 3-stage ring fed by untracked async DMA up to a
112-row tile, a 2-stage ping-pong at 128), B loaded straight to registers, fp8 16x16x128 MFMAs, and the per-row x
per-column scale applied in the epilogue. Groups of N tiles start their K walk at different K tiles, the kernel
arguments it needs first are preloaded into SGPRs, and only the last N tile checks columns when storing. Its LDS-read /
VMEM preload depth and its XCD tile remap are set per tile height. Large M uses the 8-wave 256x256 kernel of
``gemm8w``, split into row slices (each launch writes its own rows of ``out``) so that no launch ends on a mostly empty
round. Every launch writes straight into the preallocated ``out``.
"""

import functools

import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import BFloat16, Float8E4M3FN, Float32, Int8, Int32
from flydsl.expr.typing import Vector as Vec

from .aiter_flydsl import run_compiled, set_slp_vectorize_once_used

_M_MAX = 65536
# Leading arguments of the 4-wave kernel preloaded into SGPRs (A, B, m and n lead its argument list).
_KERNARG_PRELOAD = 6


def _group_m_major(wgid, grid_m, grid_n, group):
    num_wgid_in_group = group * grid_n
    first_pid_m = wgid // num_wgid_in_group * group
    remaining_m = grid_m - first_pid_m
    group_size_m = (remaining_m < group).select(remaining_m, group)
    wgid_in_group = wgid % num_wgid_in_group
    return first_pid_m + wgid_in_group % group_size_m, wgid_in_group // group_size_m


def _xcd_remap(bx, by, c_m, *, tile_m, grid_n, xcd_swizzle, dispatch_order, num_xcds=8):
    """Remap the launch's (bx, by) so that the tiles one XCD runs share B panels in its L2.

    Workgroups are dispatched round-robin over the XCDs in linear id order; ``dispatch_order`` linearizes
    (bx, by) the way the hardware does (x fastest), otherwise y-fastest."""
    _gy = (c_m + tile_m - 1) // tile_m
    if dispatch_order:
        _linear_id = bx + by * _gy
    else:
        _linear_id = bx * grid_n + by
    _num_wgs = grid_n * _gy
    _q = _num_wgs // num_xcds
    _r = _num_wgs % num_xcds
    _xcd = _linear_id % num_xcds
    _in_xcd = _linear_id // num_xcds
    _clip = (_xcd < _r).select(_xcd, _r)
    _wgid = _xcd * _q + _clip + _in_xcd
    return _group_m_major(_wgid, _gy, grid_n, fx.Index(xcd_swizzle))


@functools.cache
def _compile_4w(N, K, tile_m, tile_n, tile_k, xcd_swizzle, enable_scheduler, dsrd_preload, dvmem_preload,
                dispatch_order, a_stages=2, b_stages=2, a_async=0, k_rot=0, k_rot_div=1):
    """4-wave fp8 preshuffle GEMM, bf16 out. fn(out, A, B, scale_a, scale_b, M, N, stream).

    ``k_rot`` > 0 starts each workgroup's K walk at tile ``((by // k_rot_div) * k_rot) mod num_tiles`` (``by`` the
    remapped N tile) and wraps around: the M tiles that share a B panel keep one start, so they still read it together
    from L2, while groups of panels read different K offsets of B at the same time."""
    n_padded = ((N + tile_n - 1) // tile_n) * tile_n
    n_ragged = n_padded != N
    grid_n = n_padded // tile_n
    elem_bytes = 1
    layout_elem = Float8E4M3FN
    out_elem_cls = BFloat16
    out_elem_bytes = 2

    tile_K_perm = 128
    k_iters = tile_k // tile_K_perm
    num_tiles = K // tile_k
    m_repeat = tile_m // 16
    num_waves = 4
    n_per_wave = tile_n // num_waves
    num_acc_n = n_per_wave // 16
    acc_size = m_repeat * num_acc_n * 4

    total_threads = num_waves * 64
    a_load_bytes = 16
    bytes_per_thread_a = (tile_m * tile_k * elem_bytes) // total_threads
    num_a_loads = bytes_per_thread_a // a_load_bytes
    num_b_loads = (tile_n * tile_k * elem_bytes) // total_threads // 16
    num_ds_load = (tile_m * tile_k * elem_bytes) // 64 // 16
    num_gmem_loads = num_a_loads + num_b_loads

    # check variant: every A stage padded to at least 41 KiB, so the workgroup holds more than 80 KiB of LDS and one
    # workgroup (4 waves, 1 wave per SIMD) fits a CU; the pad is never read
    a_lds_elems = max(tile_m * tile_k, 41 * 1024)

    if a_stages == 3:

        @fx.struct
        class SharedStorage:
            a0: fx.Array[layout_elem, a_lds_elems, 16]
            a1: fx.Array[layout_elem, a_lds_elems, 16]
            a2: fx.Array[layout_elem, a_lds_elems, 16]

    else:

        @fx.struct
        class SharedStorage:
            a0: fx.Array[layout_elem, a_lds_elems, 16]
            a1: fx.Array[layout_elem, a_lds_elems, 16]

    # A, B, m and n first: they are preloaded into SGPRs (see _KERNARG_PRELOAD), so the first A DMA and B loads do not
    # wait for an s_load of the kernel arguments.
    @flyc.kernel
    def kernel_gemm(
        arg_a: fx.Tensor,
        arg_b: fx.Tensor,
        i32_m: fx.Int32,
        i32_n: fx.Int32,
        arg_c: fx.Tensor,
        arg_out: fx.Tensor,
        arg_scale_a: fx.Tensor,
        arg_scale_b: fx.Tensor,
        tiled_mma_arg: fx.TiledMma,
        tiled_copy_g2s: fx.TiledCopy,
    ):
        tid = fx.thread_idx.x
        bid_x, bid_y, bid_z = fx.block_idx
        k_off = fx.Int32(bid_z) * num_tiles

        if const_expr(xcd_swizzle > 0):
            _bx, _by = _xcd_remap(
                gpu.block_id("x"),
                gpu.block_id("y"),
                fx.Index(i32_m),
                tile_m=tile_m,
                grid_n=grid_n,
                xcd_swizzle=xcd_swizzle,
                dispatch_order=dispatch_order,
            )
            bid_x, bid_y = Int32(_bx), Int32(_by)

        if const_expr(k_rot):
            k_start = ((bid_y // k_rot_div) * k_rot) % num_tiles

        def rot(k):
            """K tile ``k`` of this workgroup's walk -> the K tile it reads."""
            if const_expr(not k_rot):
                return k
            t = k + k_start
            return (t >= num_tiles).select(t - num_tiles, t)

        _scale_atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, layout_elem))
        wave_layout = fx.make_layout((1, 4, 1), (0, 1, 0))
        tiled_mma = fx.make_tiled_mma(
            _scale_atom,
            wave_layout,
            fx.make_tile(None, None, fx.make_layout((32, 4), (1, 32))),
        )

        gA = fx.rocdl.make_buffer_tensor(
            arg_a,
            max_size=False,
            num_records_bytes=fx.Int64(i32_m) * fx.Int64(K) * fx.Int64(elem_bytes),
        )
        if const_expr(n_ragged):
            gB = fx.rocdl.make_buffer_tensor(
                arg_b,
                max_size=False,
                num_records_bytes=fx.Int64(N) * fx.Int64(K * elem_bytes),
            )
        else:
            gB = fx.rocdl.make_buffer_tensor(arg_b)
        gC = fx.rocdl.make_buffer_tensor(
            arg_c,
            max_size=False,
            num_records_bytes=fx.Int64(i32_m) * fx.Int64(N) * fx.Int64(out_elem_bytes),
        )

        tA = fx.flat_divide(gA, fx.make_tile(tile_m, tile_k))[None, None, bid_x, None]
        tB = fx.flat_divide(gB, fx.make_tile(tile_n, tile_k))[None, None, bid_y, None]
        tC = fx.flat_divide(gC, fx.make_tile(tile_m, tile_n))[None, None, bid_x, bid_y]

        buf_copy = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), layout_elem)
        uni_copy = fx.make_copy_atom(fx.UniversalCopy128b(), layout_elem)

        thr_mma = tiled_mma.thr_slice(tid)
        thr_s2r = fx.make_tiled_copy_A(buf_copy, tiled_mma).get_slice(tid)
        thr_g2r_B = fx.make_tiled_copy_B(buf_copy, tiled_mma).get_slice(tid)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        k_blocks16 = (tile_k * elem_bytes) // 16
        swz_bits = k_blocks16.bit_length() - 1
        swz = fx.SwizzleType.get(swz_bits, 4, swz_bits)

        def _make_sA(arr):
            return fx.make_view(
                arr.ptr,
                fx.make_composed_layout(
                    fx.static(swz),
                    fx.make_ordered_layout((tile_m, tile_k), (1, 0)),
                ),
            )

        a_arrs = [lds.a0, lds.a1] + ([lds.a2] if a_stages == 3 else [])
        sA_stages = [_make_sA(arr) for arr in a_arrs]
        pA_s2r_stages = [thr_s2r.partition_S(s) for s in sA_stages]
        pB_g = thr_g2r_B.partition_S(tB)

        frag_A = thr_mma.make_fragment_A(sA_stages[0])
        frag_B_single_layout = thr_mma.partition_B(tB).layout(None, None, None, 0)
        frag_B_stages = [fx.make_fragment_like(frag_B_single_layout, layout_elem.ir_type) for _ in range(b_stages)]
        frag_C = thr_mma.make_fragment_C(tC)
        frag_A_retile = thr_s2r.retile(frag_A)
        frag_B_retile_stages = [thr_g2r_B.retile(b) for b in frag_B_stages]
        buf_copy_out = fx.make_copy_atom(fx.rocdl.BufferCopy16b(0), out_elem_cls)
        thr_r2g_C = fx.make_tiled_copy_C(buf_copy_out, tiled_mma).get_slice(tid)
        pC_g = thr_r2g_C.partition_S(tC)
        frag_C_out = fx.make_fragment_like(frag_C, out_elem_cls.ir_type)
        frag_C_retile = thr_r2g_C.retile(frag_C_out)

        # A goes global->LDS by DMA: untracked (waited by asyncmark groups) or tracked by the compiler.
        if const_expr(a_async):
            dma_atom = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), 128)
        else:
            dma_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), 128)
        gA_flat = fx.rocdl.make_buffer_tensor(
            fx.Tensor(fx.make_view(fx.get_iter(arg_a), fx.make_layout(_M_MAX * K, 1))),
            max_size=False,
            num_records_bytes=fx.Int64(i32_m) * fx.Int64(K) * fx.Int64(elem_bytes),
        )
        gA_div = fx.logical_divide(gA_flat, fx.make_layout(1, 1))
        sA_i8_ptr = [fx.recast_iter(Int8, arr.ptr) for arr in a_arrs]
        bx_m = bid_x * tile_m
        dma_wave_id = tid // 64
        step_bytes = total_threads * a_load_bytes
        wave_stride_bytes = 64 * a_load_bytes
        k_blocks16_dma = (tile_k * elem_bytes) // 16
        elems_per_16b = 16 // elem_bytes

        def dma_a_to_lds(k_tile_val, stage):
            wave_off = rocdl.readfirstlane(fx.Int32.ir_type, dma_wave_id * wave_stride_bytes)
            lds_ptr = fx.add_offset(sA_i8_ptr[stage], wave_off)
            base_k = (k_off + rot(k_tile_val)) * tile_k
            for i in range_constexpr(num_a_loads):
                if const_expr(i > 0):
                    lds_ptr = fx.add_offset(lds_ptr, step_bytes)
                pos_bytes = i * total_threads * a_load_bytes + tid * a_load_bytes
                elem_idx = pos_bytes // elem_bytes
                m = elem_idx // tile_k
                k = elem_idx % tile_k
                k_swz = k ^ ((m % k_blocks16_dma) * elems_per_16b)
                gmem_byte = ((bx_m + m) * K + base_k + k_swz) * elem_bytes
                dst = fx.make_view(lds_ptr, fx.make_layout(1, 1))
                src = fx.slice(gA_div, (None, fx.Int32(gmem_byte)))
                fx.copy(dma_atom, src, dst)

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
            element_k_per_mfma = 128
            num_mfma_per_tile_k = tile_k // element_k_per_mfma
            mfma_total = num_mfma_per_tile_k * m_repeat * mfma_group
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
            idx_ds_read = dsrd_preload_eff
            idx_gmem_load = dvmem_preload_eff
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
            rocdl.sched_barrier(0)

        def mma_kloop(a_stage, cur_frag_B):
            for ki in range_constexpr(k_iters):
                fx.copy(uni_copy, pA_s2r_stages[a_stage][None, None, ki], frag_A_retile[None, None, ki])
                fx.gemm(tiled_mma, frag_C, frag_A[None, None, ki], cur_frag_B[None, None, ki], frag_C)

        def pipeline_2stage(read_stage, next_k_val=None, read_next=True):
            write_stage = read_stage ^ 1
            cur_frag_B = frag_B_stages[read_stage]
            do_next = read_next and next_k_val is not None
            if const_expr(do_next):
                dma_a_to_lds(next_k_val, write_stage)
                fx.copy(buf_copy, pB_g[None, None, None, k_off + rot(next_k_val)], frag_B_retile_stages[write_stage])
            mma_kloop(read_stage, cur_frag_B)
            if const_expr(enable_scheduler):
                hot_loop_scheduler()
            if const_expr(do_next):
                rocdl.s_waitcnt(num_b_loads)
            gpu.barrier()

        acc_zero = fx.full(acc_size, 0.0, Float32)
        ring = a_stages == 3 or b_stages == 3 or a_async != 0
        if const_expr(not ring):
            dma_a_to_lds(fx.Int32(0), 0)
            fx.copy(buf_copy, pB_g[None, None, None, k_off + rot(fx.Int32(0))], frag_B_retile_stages[0])
            frag_C.store(acc_zero)
            rocdl.s_waitcnt(num_b_loads)
            gpu.barrier()
            rocdl.sched_barrier(0)

            is_odd_tiles = (num_tiles % 2) == 1
            tail = 1 if is_odd_tiles else 2
            loop_end = (num_tiles - tail) // 2

            def two_tiles(k_base):
                pipeline_2stage(read_stage=0, next_k_val=k_base + fx.Int32(1))
                pipeline_2stage(read_stage=1, next_k_val=k_base + fx.Int32(2))

            if const_expr(loop_end > 0):
                for iv in range_constexpr(loop_end):
                    two_tiles(fx.Int32(iv * 2))
            k_tail0 = num_tiles - tail
            for j in range_constexpr(tail - 1):
                pipeline_2stage(read_stage=(k_tail0 + j) % 2, next_k_val=fx.Int32(k_tail0 + j + 1))

        by_n = bid_y * tile_n
        wave_id = gpu.thread_id("x") // 64
        lane_id = gpu.thread_id("x") % 64
        lane_div_16 = lane_id // 16
        lane_mod_16 = lane_id % 16

        def _epi_tiles(arg, tile_elems, *, max_size=True, num_records_bytes=None):
            view = fx.rocdl.make_buffer_tensor(arg, max_size=max_size, num_records_bytes=num_records_bytes)
            return fx.logical_divide(view, fx.make_layout(tile_elems, 1))

        def _epi_read1(tiles, idx, elem_ty, atom):
            r = fx.make_rmem_tensor(fx.make_layout(1, 1), elem_ty)
            fx.copy(atom, fx.slice(tiles, (None, fx.Int32(idx))), r)
            return fx.memref_load_vec(r)[0]

        def load_epi_operands():
            if const_expr(n_ragged):
                sb_tiles = _epi_tiles(arg_scale_b, 1, max_size=False, num_records_bytes=N * 4)
            else:
                sb_tiles = _epi_tiles(arg_scale_b, 1)
            sb_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(0), fx.Float32)
            s_b = [
                _epi_read1(sb_tiles, by_n + (ni * num_waves + wave_id) * 16 + lane_mod_16, fx.Float32, sb_atom)
                for ni in range_constexpr(num_acc_n)
            ]
            sa_tiles = _epi_tiles(arg_scale_a, 4, max_size=False, num_records_bytes=fx.Int64(i32_m) * 4)
            sa_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.Float32)
            s_a = []
            for mi in range_constexpr(m_repeat):
                r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32)
                idx = fx.Int32(bx_m + mi * 16 + lane_div_16 * 4) // 4
                fx.copy(sa_atom, fx.slice(sa_tiles, (None, idx)), r)
                s_a.append(fx.memref_load_vec(r).bitcast(fx.Float32))
            return s_a, s_b

        overlap_epi_load = acc_size <= 64
        s_a_vals = s_b_vals = None
        if const_expr(not ring):
            if const_expr(overlap_epi_load):
                s_a_vals, s_b_vals = load_epi_operands()

            pipeline_2stage(read_stage=(num_tiles - 1) % 2, read_next=False)

            if const_expr(not overlap_epi_load):
                s_a_vals, s_b_vals = load_epi_operands()
        else:
            # Distance-(stages-1) ring, fully unrolled with compile-time stage indices. The issue order of the VMEM
            # groups is tracked here so that each wait leaves exactly the newer groups in flight.
            issued = []

            def issue_a(kt):
                dma_a_to_lds(fx.Int32(kt), kt % a_stages)
                if const_expr(a_async):
                    rocdl.asyncmark()
                issued.append(("a", kt, num_a_loads))

            def issue_b(kt):
                fx.copy(
                    buf_copy, pB_g[None, None, None, k_off + rot(fx.Int32(kt))], frag_B_retile_stages[kt % b_stages]
                )
                issued.append(("b", kt, num_b_loads))

            def wait_a(kt):
                pos = [x[:2] for x in issued].index(("a", kt))
                if const_expr(a_async):
                    rocdl.wait_asyncmark(sum(1 for x in issued[pos + 1:] if x[0] == "a"))
                else:
                    newer = sum(x[2] for x in issued[pos + 1:])
                    rocdl.s_waitcnt(vmcnt=newer, lgkmcnt=0)

            issue_a(0)
            issue_b(0)
            if const_expr(a_stages == 3 and num_tiles > 1):
                issue_a(1)
            if const_expr(b_stages == 3 and num_tiles > 1):
                issue_b(1)
            frag_C.store(acc_zero)
            wait_a(0)
            gpu.barrier()
            rocdl.sched_barrier(0)
            for kt in range_constexpr(num_tiles):
                if const_expr(kt == num_tiles - 1 and overlap_epi_load):
                    s_a_vals, s_b_vals = load_epi_operands()
                if const_expr(kt + (a_stages - 1) < num_tiles):
                    issue_a(kt + a_stages - 1)
                if const_expr(kt + (b_stages - 1) < num_tiles):
                    issue_b(kt + b_stages - 1)
                mma_kloop(kt % a_stages, frag_B_stages[kt % b_stages])
                if const_expr(enable_scheduler):
                    hot_loop_scheduler()
                if const_expr(kt + 1 < num_tiles):
                    wait_a(kt + 1)
                    gpu.barrier()
            if const_expr(not overlap_epi_load):
                s_a_vals, s_b_vals = load_epi_operands()

        acc_vec = Vec(frag_C.load())
        out_elems = []
        for p in range_constexpr(acc_size):
            ni = p // (m_repeat * 4)
            mi = (p // 4) % m_repeat
            ii = p % 4
            val_s = (acc_vec[p] * s_a_vals[mi][ii]) * s_b_vals[ni]
            out_elems.append(val_s.to(out_elem_cls))
        frag_C_out.store(Vec.from_elements(out_elems, out_elem_cls))

        if const_expr(n_ragged):
            # Every N tile but the last lies inside N: those store through the tiled copy (rows past m fall outside
            # C's buffer range). Only the last N tile pays a per-element column check.
            def _store_ragged():
                c_tiles = _epi_tiles(
                    arg_out,
                    1,
                    max_size=False,
                    num_records_bytes=(fx.Int64(i32_m) * fx.Int64(i32_n) * fx.Int64(out_elem_bytes)),
                )
                scalar_out = fx.make_rmem_tensor(fx.make_layout(1, 1), out_elem_cls)
                scalar_atom = fx.make_copy_atom(fx.rocdl.BufferCopy16b(0), out_elem_cls)
                final_values = Vec(frag_C_out.load())
                oob = i32_m * i32_n
                for p in range_constexpr(acc_size):
                    ni = p // (m_repeat * 4)
                    mi = (p // 4) % m_repeat
                    ii = p % 4
                    row = bx_m + mi * 16 + lane_div_16 * 4 + ii
                    col = by_n + (ni * num_waves + wave_id) * 16 + lane_mod_16
                    safe_index = (col < i32_n).select(fx.Int32(row * i32_n + col), oob)
                    fx.memref_store_vec(fx.full(1, final_values[p], out_elem_cls), scalar_out)
                    fx.copy(scalar_atom, scalar_out, fx.slice(c_tiles, (None, safe_index)))

            def _store_tile():
                fx.copy(buf_copy_out, frag_C_retile, pC_g)

            if by_n + tile_n <= i32_n:
                _store_tile()
            else:
                _store_ragged()
        else:
            fx.copy(buf_copy_out, frag_C_retile, pC_g)

    @flyc.jit
    def launch_gemm(
        arg_out: fx.Tensor,
        arg_a: fx.Tensor,
        arg_b: fx.Tensor,
        arg_scale_a: fx.Tensor,
        arg_scale_b: fx.Tensor,
        i32_m: fx.Int32,
        i32_n: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, layout_elem))
        k_perm = fx.make_layout((8, 4, 2), (1, 16, 8))
        wave_layout = fx.make_layout((1, 4, 1), (0, 1, 0))
        tiled_mma = fx.make_tiled_mma(mma_atom, wave_layout, fx.make_tile(None, None, k_perm))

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
        n0 = n_padded // 16
        k0 = k_bytes_b // 64
        s_nlane = kp_elems
        s_klane = 16 * s_nlane
        s_k0 = 4 * s_klane
        s_n0 = k0 * s_k0
        preshuffle_B = fx.Tensor(
            fx.make_view(
                fx.get_iter(arg_b),
                fx.make_layout(((16, n0), (kp_elems, 4, k0)), ((s_nlane, s_n0), (1, s_klane, s_k0))),
            )
        )
        arg_a_2d = fx.Tensor(fx.make_view(fx.get_iter(arg_a), fx.make_layout((_M_MAX, K), (K, 1))))
        # Tiled view of out over the padded N with out's real row stride N; the last N tile never goes through it.
        arg_c_2d = fx.Tensor(fx.make_view(fx.get_iter(arg_out), fx.make_layout((_M_MAX, n_padded), (N, 1))))

        gx = (i32_m + (tile_m - 1)) // tile_m
        gy = (i32_n + (tile_n - 1)) // tile_n

        kernel_gemm(
            arg_a_2d,
            preshuffle_B,
            i32_m,
            i32_n,
            arg_c_2d,
            arg_out,
            arg_scale_a,
            arg_scale_b,
            tiled_mma,
            tiled_copy_g2s,
            value_attrs={"rocdl.waves_per_eu": None},
        ).launch(grid=(gx, gy, 1), block=(total_threads, 1, 1), stream=stream)

    # SLP "vectorize once used" off; FlyDSL >= 0.4.1 exposes it only as an LLVM option.
    set_slp_vectorize_once_used(launch_gemm, False)
    launch_gemm.compile_hints.setdefault("llvm_options", {}).update(
        {"amdgpu-kernarg-preload": True, "amdgpu-kernarg-preload-count": _KERNARG_PRELOAD}
    )
    return launch_gemm


@functools.cache
def _compile_8w(K, waves_per_eu, xcd_swizzle, tile_m=256, h0=8):
    """The 8-wave kernel of ``gemm8w``, tile_m x 256 tiles (h0 fragment rows in the first LDS half).
    fn(A, B, out, scale_a, scale_b, M, N, stream)."""
    from .gemm8w import compile_fp8_gemm_8w

    return compile_fp8_gemm_8w(
        K=K,
        BLOCK_M=256,
        BLOCK_N=256,
        b_preshuffled=True,
        waves_per_eu=waves_per_eu,
        xcd_swizzle=xcd_swizzle,
        tile_m=tile_m,
        h0=h0,
    )


# One row per tile height (128-wide N gives 50 N tiles, so <= 5 M tiles keep one round of ~250 workgroups):
# tile_m, XCD group, scheduler hints, LDS-read preload, VMEM preload, dispatch-order remap, A LDS stages,
# B register stages, A by untracked async DMA, K-start step, N tiles per K-start group.
_SMALL = (
    # Up to 112 rows A runs a 3-stage ring fed by untracked async DMA: a tracked DMA makes the backend wait for every
    # LDS DMA in flight before the next LDS read, so A could not run two tiles ahead. 128 rows keep the 2-stage
    # tracked ping-pong with scheduling hints, as a ring there is slower.

    # Workgroups that all start at K tile 0 read B at addresses with the same low bits; groups of 13 or 7 N tiles
    # (about one XCD's share) start 1 or 2 K tiles apart, while the M tiles of one N tile keep one start.
    (64, 8, False, 8, 4, True, 3, 2, 1, 1, 13),
    (80, 5, False, 8, 8, True, 3, 2, 1, 1, 7),
    (96, 8, False, 6, 6, True, 3, 2, 1, 1, 7),
    (112, 8, False, 12, 4, True, 3, 2, 1, 1, 7),
    (128, 5, True, 12, 2, True, 2, 2, 0, 2, 7),
)
# The m=8192 tail runs right after the 8-wave head with its own configuration: y-fastest remap, scheduling hints,
# 2-stage tracked A, one K start.
_TAIL = (112, 8, True, 12, 4, False, 2, 2, 0, 0, 1)


def _small_cfg(m: int) -> tuple:
    for cfg in _SMALL:
        if m <= 5 * cfg[0]:
            return cfg
    return _SMALL[-1][:1] + (4,) + _SMALL[-1][2:]


@functools.cache
def _plan(m: int, n: int, k: int) -> tuple:
    """Row slices ``(r0, r1, kind, config)`` covering ``[0, m)``, each written by exactly one launch."""

    def small(r0, r1, tail=False):
        tm, *rest = _TAIL if tail else _small_cfg(r1 - r0)
        return (r0, r1, "4w", _compile_4w(n, k, tm, 128, 256, *rest))

    def big(r0, r1, waves_per_eu, xcd_swizzle, tile_m=256, h0=8):
        return (r0, r1, "8w", _compile_8w(k, waves_per_eu, xcd_swizzle, tile_m, h0))

    # check variant: the 4-wave kernel at every m, LDS padded to one workgroup per CU
    return (small(0, m),)
    if m <= 4096:
        # 208-row tiles (7 + 6 fragment rows per LDS half): m=2048 is 10 x 25 = 250 workgroups, one round on 256 CUs,
        # and m=4096 is 500, about two, where 256-row tiles leave 56 CUs idle in every round.
        return (big(0, m, 4, 5 if m <= 2048 else 8, 208, 7),)
    # 7680 rows = 30x25 = 750 workgroups, about 3 rounds on 256 CUs; a short remainder of rows goes to the 4-wave
    # one-round kernel instead of a fourth, nearly empty 8-wave round.
    head = (m // 7680) * 7680 if m - (m // 7680) * 7680 <= 640 else 0
    if head == m or head == 0:
        return (big(0, m, 1, 8),)
    return (big(0, head, 2, 8), small(head, m, tail=True))


def _launch_4w(exe, a, b, a_scale, b_scale, out):
    run_compiled(
        exe,
        out.view(-1),
        a.view(torch.int8).view(-1),
        b.view(torch.int8).view(-1),
        a_scale.view(-1),
        b_scale.view(-1),
        a.shape[0],
        b.shape[0],
        fx.Stream(torch.cuda.current_stream()),
    )


def _launch_8w(exe, a, b, a_scale, b_scale, out):
    run_compiled(
        exe,
        a.view(torch.int8).view(-1),
        b.view(torch.int8).view(-1),
        out.view(-1),
        a_scale.view(-1),
        b_scale.view(-1),
        a.shape[0],
        b.shape[0],
        fx.Stream(torch.cuda.current_stream()),
    )


def run(*, a, b, a_scale, b_scale, trans_b, bias, out_dtype, out):
    for r0, r1, kind, cfg in _plan(a.shape[0], b.shape[0], a.shape[1]):
        whole = r0 == 0 and r1 == a.shape[0]
        aa, sa, oo = (a, a_scale, out) if whole else (a[r0:r1], a_scale[r0:r1], out[r0:r1])
        if kind == "4w":
            _launch_4w(cfg, aa, b, sa, b_scale, oo)
        else:
            _launch_8w(cfg, aa, b, sa, b_scale, oo)
