# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.

"""8-wave fp8 GEMM with per-row x per-column scales on a preshuffled B, tiles of up to 256x256 (gfx950).

aiter's FlyDSL 8-wave kernel with these changes: the MFMAs of each quadrant cluster issue in a snake order, so every
two consecutive MFMAs share an operand; B's rows are permuted in the LDS fill so each lane holds two adjacent output
columns and stores them as one dword; the tile's row and column scales are staged in LDS during the prologue.
A tile can also be shorter than 256 rows (``tile_m``, a multiple of 16): each LDS half keeps its 128-row fill, and its
16-row fragments are split between the two waves that share a SIMD, the one that takes an odd fragment issuing its
MFMAs under a wave-uniform branch, so every SIMD runs tile_m / 256 of the 256-row tile's MFMAs; a half's fill loads
only the rows the tile uses.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec

from .aiter_flydsl import ceildiv, set_slp_vectorize_once_used, split_row_major_2d


def make_fp8_buffer_tensor(arg_i8, fp8_ir_t):
    # max_size=False with no num_records_bytes: cosize(layout) becomes a
    # runtime expression because TensorAdaptor defaults to layout-dynamic
    # memref (post #554), so the descriptor adapts to the actual tensor
    # extent and no longer bakes the first-call's shape into IR.
    t_i8 = fx.rocdl.make_buffer_tensor(arg_i8, max_size=False)
    iter_i8 = fx.get_iter(t_i8)
    f8_buf_ptr_ty = fx.PointerType.get(
        elem_ty=fp8_ir_t,
        address_space=rocdl.TargetAddressSpace.BufferDesc,
        alignment=fx.PointerType(iter_i8.type).alignment,
    )
    iter_f8 = fx.recast_iter(f8_buf_ptr_ty, iter_i8)
    return fx.Tensor(fx.make_view(iter_f8, fx.get_layout(t_i8)))


def swizzle_128(row, col):
    offset = row * 128 + col
    swizzle = ((offset % (16 * 128)) >> 8) << 4
    swizzled_offset = offset ^ swizzle
    return swizzled_offset // 128, swizzled_offset % 128


def compute_global_swizzle(lane_id, wave_id, K, n_rounds, preshuffled, pair_rows=False):
    offsets = []
    n_waves = fx.block_dim.x // 64
    for round in range_constexpr(n_rounds):
        if const_expr(preshuffled):
            row = lane_id % 8 + wave_id * 8 + round * (n_waves * 8)
            if const_expr(pair_rows):
                # LDS row 32b + 16t + m holds B row 32b + 2m + t: a wave's two 16-column fragments then hold adjacent
                # output columns 2m and 2m + 1 in each lane.
                row = (row // 32) * 32 + (row % 16) * 2 + (row % 32) // 16
            col = (lane_id // 8) * 16
            offsets.append(
                (row // 16) * (K * 16)
                + (row % 16) * 16
                + (col // 64) * 1024
                + ((col % 64) // 16) * 256
                + (col % 16)
            )
        else:
            row = lane_id // 8 + wave_id * 8 + round * (n_waves * 8)
            col = (lane_id % 8) * 16
            r, c = swizzle_128(row, col)
            offsets.append(r * K + c)
    return offsets


def pack_i32x4_i32x8(lo, hi):
    # Pack two i32x4 as one i32x8
    return lo.shuffle(hi, list(range(8)))


def wait_barrier(count):
    _llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string=f"s_waitcnt vmcnt({count})\ns_barrier",
        constraints="",
        has_side_effects=True,
    )


class G2SLoader:
    def __init__(self, gl_src, gl_offsets, n_load_steps, lds_dtype, wave_id):
        self.g2lds_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), 128)
        self.LdsPtr_t = fx.PointerType.get(lds_dtype, 2, 512)
        self.gl_src = gl_src
        self.gl_offsets = gl_offsets
        self.n_load_steps = n_load_steps
        self.wave_id = wave_id
        self.n_waves = fx.block_dim.x // 64

    def _lds_dst_at(self, lds_dst, step):
        step_off = self.wave_id * 1024 + step * (self.n_waves * 1024)
        base_i32 = fx.Int32(fx.ptrtoint(lds_dst.ptr))
        sum_i32 = base_i32 + fx.Int32(step_off)
        lds_ptr = fx.inttoptr(self.LdsPtr_t, sum_i32)
        return fx.make_view(lds_ptr, fx.make_layout(1, 1))

    def load(self, lds_dst, k_offset):
        for step in range_constexpr(self.n_load_steps):
            src = fx.slice(self.gl_src, (None, fx.Int32(self.gl_offsets[step])))
            dst = self._lds_dst_at(lds_dst, step)
            fx.copy(self.g2lds_atom, src, dst, soffset=fx.Int32(k_offset))

    def load_one(self, lds_dst, k_offset, step):
        src = fx.slice(self.gl_src, (None, fx.Int32(self.gl_offsets[step])))
        dst = self._lds_dst_at(lds_dst, step)
        fx.copy(self.g2lds_atom, src, dst, soffset=fx.Int32(k_offset))


class G2SLoaderRows(G2SLoader):
    """G2SLoader for an A half of which only the first ``rows`` rows (64 < rows <= 128, a multiple of 8) are used:
    the second 64-row step loads rows / 8 - 8 rows per wave, packed in LDS, and the caller masks off the other lanes,
    so every wave still issues one load per step and the vmcnt accounting is unchanged."""

    def __init__(self, gl_src, lane_id, wave_id, K, rows, lds_dtype):
        rpw = rows // 8 - 8
        offsets = []
        for step, r_per_wave in ((0, 8), (1, rpw)):
            row = step * 64 + wave_id * r_per_wave + lane_id // 8
            r, c = swizzle_128(row, (lane_id % 8) * 16)
            offsets.append(r * K + c)
        super().__init__(gl_src, offsets, 2, lds_dtype, wave_id)
        self.rpw = rpw

    def _lds_dst_at(self, lds_dst, step):
        step_off = self.wave_id * 1024 if step == 0 else 8192 + self.wave_id * (self.rpw * 128)
        base_i32 = fx.Int32(fx.ptrtoint(lds_dst.ptr))
        lds_ptr = fx.inttoptr(self.LdsPtr_t, base_i32 + fx.Int32(step_off))
        return fx.make_view(lds_ptr, fx.make_layout(1, 1))

    def load_step(self, lds_dst, k_offset, step):
        src = fx.slice(self.gl_src, (None, fx.Int32(self.gl_offsets[step])))
        fx.copy(self.g2lds_atom, src, self._lds_dst_at(lds_dst, step), soffset=fx.Int32(k_offset))


class S2RLoader:
    def __init__(self, wave_idx, n_tiles, row_base=None):
        self.lane_id = fx.thread_idx.x % 64
        self.wave_idx = wave_idx
        self.n_tiles = n_tiles
        self.row_base = row_base

    def _vec_load_16xf8(self, lds_src, offset):
        off_tup = fx.make_int_tuple(offset)
        ptr_off = fx.add_offset(lds_src.ptr, off_tup)
        i8_iter = fx.recast_iter(fx.Uint8, ptr_off)
        view = fx.make_view(i8_iter, fx.make_layout(16, 1))
        return view.load()

    def load(self, lds_src, preshuffled=False):
        frag = []
        for i in range_constexpr(self.n_tiles):
            halves = []
            base = self.wave_idx * (self.n_tiles * 16) if self.row_base is None else self.row_base
            row = base + i * 16 + self.lane_id % 16
            for step in range_constexpr(2):
                col = (self.lane_id // 16) * 16 + step * 64
                if const_expr(preshuffled):
                    offset = (row // 8) * 1024 + (row % 8) * 16 + (col // 16) * 128
                else:
                    row_swz, col_swz = swizzle_128(row, col)
                    offset = row_swz * 128 + col_swz
                v = self._vec_load_16xf8(lds_src, offset)
                halves.append(v.bitcast(fx.Int32))
            frag.append(pack_i32x4_i32x8(halves[0], halves[1]))
        return frag

    def load_one(self, lds_src, lds_offset):
        v = self._vec_load_16xf8(lds_src, lds_offset)
        return v.bitcast(fx.Int32)


class StoreC:
    def __init__(
        self, A_scale, B_scale, C, c_rows, c_cols, c_idx_fn, n_tiles_a, n_tiles_b
    ):
        self.c_rows = c_rows
        self.c_cols = c_cols
        self.lane_id = fx.thread_idx.x % 64
        self.c_idx_fn = c_idx_fn
        self.n_tiles_a = n_tiles_a
        self.n_tiles_b = n_tiles_b
        # Exact byte counts from compile-time shape (BF16 C output, FP32 scales).
        # ``num_records_bytes`` is required when ``max_size=False`` -- see
        # ``make_buffer_tensor`` docstring for the silent-OOB rationale.
        c_nbytes = c_rows * c_cols * 2  # BFloat16 = 2 bytes
        sa_nbytes = c_rows * 4  # Float32 row-wise scale
        sb_nbytes = c_cols * 4  # Float32 col-wise scale
        gC = fx.rocdl.make_buffer_tensor(C, max_size=False, num_records_bytes=c_nbytes)
        gSA = fx.rocdl.make_buffer_tensor(
            A_scale, max_size=False, num_records_bytes=sa_nbytes
        )
        gSB = fx.rocdl.make_buffer_tensor(
            B_scale, max_size=False, num_records_bytes=sb_nbytes
        )
        self.c_div = fx.logical_divide(gC, fx.make_layout(1, 1))
        self.sa_div = fx.logical_divide(gSA, fx.make_layout(1, 1))
        self.sb_div = fx.logical_divide(gSB, fx.make_layout(1, 1))

        self.scale_atom_4 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float32)
        self.scale_atom_1 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        self.out_atom_1 = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
        self.reg_f32_4 = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32)
        self.reg_f32_1 = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float32)
        self.reg_bf16_1 = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.BFloat16)
        self.out_atom_2 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.BFloat16)
        self.reg_bf16_2 = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.BFloat16)

    def _load_scale_vec4(self, row):
        fx.copy(
            self.scale_atom_4,
            fx.slice(self.sa_div, (None, fx.Int32(row))),
            self.reg_f32_4,
        )
        return Vec(fx.memref_load_vec(self.reg_f32_4))

    def _load_scale_scalar(self, col):
        fx.copy(
            self.scale_atom_1,
            fx.slice(self.sb_div, (None, fx.Int32(col))),
            self.reg_f32_1,
        )
        return Vec(fx.memref_load_vec(self.reg_f32_1))[0]

    def _store_bf16(self, value_bf16, c_index):
        fx.memref_store_vec(fx.full(1, value_bf16, fx.BFloat16), self.reg_bf16_1)
        fx.copy(
            self.out_atom_1,
            self.reg_bf16_1,
            fx.slice(self.c_div, (None, fx.Int32(c_index))),
        )

    def store_pairs_lds(self, c_frag, base_row, base_col, row_t, col_t, sa_ptr, sb_ptr, n_tiles_a=None):
        """Store a quadrant whose two 16-column fragments hold columns 2m and 2m + 1 (B rows paired in the fill): one
        4-byte store per row and column pair, so 16 lanes write 64 contiguous bytes of a row. The scales are read from
        LDS at tile-relative rows ``row_t`` and columns ``col_t``."""
        n_a = self.n_tiles_a if n_tiles_a is None else n_tiles_a
        a_scales = []
        for i in range_constexpr(n_a):
            p = fx.add_offset(sa_ptr, fx.make_int_tuple(row_t + i * 16 + (self.lane_id // 16) * 4))
            a_scales.append(Vec(fx.make_view(p, fx.make_layout(4, 1)).load()))
        pb = fx.add_offset(sb_ptr, fx.make_int_tuple(col_t + (self.lane_id % 16) * 2))
        b_pair = Vec(fx.make_view(pb, fx.make_layout(2, 1)).load())
        col = base_col + (self.lane_id % 16) * 2
        col_valid = col < self.c_cols
        oob = fx.Int32(self.c_rows * self.c_cols)
        for ti in range_constexpr(n_a):
            row = base_row + ti * 16 + (self.lane_id // 16) * 4
            v0 = Vec(c_frag[self.c_idx_fn(ti, 0)])
            v1 = Vec(c_frag[self.c_idx_fn(ti, 1)])
            for i in range_constexpr(4):
                x0 = (v0[i] * (a_scales[ti][i] * b_pair[0])).to(fx.BFloat16)
                x1 = (v1[i] * (a_scales[ti][i] * b_pair[1])).to(fx.BFloat16)
                fx.memref_store_vec(Vec.from_elements([x0, x1], fx.BFloat16), self.reg_bf16_2)
                c_index = (row + i) * self.c_cols + col
                fx.copy(self.out_atom_2, self.reg_bf16_2, fx.slice(self.c_div, (None, fx.Int32(col_valid.select(c_index, oob)))))

    def store(self, c_frag, base_row, base_col):
        a_scales = [
            self._load_scale_vec4(base_row + i * 16 + (self.lane_id // 16) * 4)
            for i in range_constexpr(self.n_tiles_a)
        ]
        b_scales = [
            self._load_scale_scalar(base_col + i * 16 + self.lane_id % 16)
            for i in range_constexpr(self.n_tiles_b)
        ]
        for ti in range_constexpr(self.n_tiles_a):
            row = base_row + ti * 16 + (self.lane_id // 16) * 4
            for tj in range_constexpr(self.n_tiles_b):
                col = base_col + tj * 16 + self.lane_id % 16
                col_valid = col < self.c_cols
                oob = fx.Int32(self.c_rows * self.c_cols)
                vec_f32 = Vec(c_frag[self.c_idx_fn(ti, tj)])
                for i in range_constexpr(4):
                    scaled = (vec_f32[i] * (a_scales[ti][i] * b_scales[tj])).to(
                        fx.BFloat16
                    )
                    c_index = (row + i) * self.c_cols + col
                    self._store_bf16(scaled, col_valid.select(c_index, oob))


class Mfma16x16x128:
    def __init__(self, n_tiles_a, n_tiles_b):
        self.atom = fx.make_mma_atom(
            fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, fx.Float8E4M3FN)
        )
        self.zero_value = fx.full(4, 0.0, fx.Float32)
        self.n_tiles_a = n_tiles_a
        self.n_tiles_b = n_tiles_b

    def idx(self, i, j):
        return i * self.n_tiles_b + j

    def _make_operand_frag(self, value):
        frag = fx.make_rmem_tensor(8, fx.Int32)
        frag.store(Vec(value))
        return frag

    def _make_accum_frag(self, value):
        frag = fx.make_rmem_tensor(4, fx.Float32)
        frag.store(Vec(value))
        return frag

    def _do_mma(self, a, b, c):
        a_frag = self._make_operand_frag(a)
        b_frag = self._make_operand_frag(b)
        c_frag = self._make_accum_frag(c)
        fx.gemm(self.atom, c_frag, a_frag, b_frag, c_frag)
        return c_frag.load().ir_value()

    def call(self, a, b, c, *, set_prio=True, extra=None):
        assert len(a) == self.n_tiles_a
        assert len(b) == self.n_tiles_b
        assert len(c) == self.n_tiles_a * self.n_tiles_b

        a_frags = [
            self._make_operand_frag(a[idx]) for idx in range_constexpr(self.n_tiles_a)
        ]
        b_frags = [
            self._make_operand_frag(b[idx]) for idx in range_constexpr(self.n_tiles_b)
        ]
        c_frags = [
            self._make_accum_frag(c[idx])
            for idx in range_constexpr(self.n_tiles_a * self.n_tiles_b)
        ]
        if const_expr(set_prio):
            rocdl.s_setprio(1)
        for i in range_constexpr(self.n_tiles_a):
            # Snake order: rows of A in turn, every other row's B tiles reversed, so consecutive MFMAs share an operand.
            for jj in range_constexpr(self.n_tiles_b):
                j = jj if i % 2 == 0 else self.n_tiles_b - 1 - jj
                cf = c_frags[self.idx(i, j)]
                fx.gemm(self.atom, cf, a_frags[i], b_frags[j], cf)
        if const_expr(extra is not None):
            extra(b_frags)
        if const_expr(set_prio):
            rocdl.s_setprio(0)
            rocdl.s_barrier()
        return [
            c_frags[idx].load().ir_value()
            for idx in range_constexpr(self.n_tiles_a * self.n_tiles_b)
        ]

    def call_one(self, a, b, c, i, j):
        assert i < self.n_tiles_a and j < self.n_tiles_b

        return self._do_mma(a[i], b[j], c[self.idx(i, j)])


def _xcd_swizzle_any(num_pid_m, num_pid_n, wgm):
    """XCD-aware tile remap that works for any workgroup count. This function is used to swizzle the tile indices to improve the L2 reuse."""
    NUM_XCDS = 8

    wgid = fx.block_idx.x
    num_wg = num_pid_m * num_pid_n

    # Hardware dispatches workgroup i to XCD (i % NUM_XCDS). Invert that so
    # logically adjacent tiles share an XCD, and thus its L2.
    xcd = wgid % NUM_XCDS
    intra_xcd = wgid // NUM_XCDS
    base = num_wg // NUM_XCDS
    extra = num_wg % NUM_XCDS
    wgid_remap = xcd * base + fx.min(xcd, extra) + intra_xcd

    # Group-of-WGM row swizzle for L2 reuse within one XCD.
    num_wgid_in_group = wgm * num_pid_n
    group_id, intra_group = split_row_major_2d(wgid_remap, num_wgid_in_group)
    first_pid_m = group_id * wgm
    group_size_m = fx.min(num_pid_m - first_pid_m, wgm)
    pid_n, intra_group_m = split_row_major_2d(intra_group, group_size_m)
    return first_pid_m + intra_group_m, pid_n


def compile_fp8_gemm_8w(
    *,
    K: int,
    BLOCK_M: int = 256,
    BLOCK_N: int = 256,
    b_preshuffled: bool = False,
    waves_per_eu: int = 2,
    xcd_swizzle: int = 0,
    tile_m: int = 256,
    h0: int = 8,
):
    BLOCK_K = 128

    assert (
        BLOCK_M >= 128 and BLOCK_N >= 256 and BLOCK_M % 128 == 0 and BLOCK_N % 256 == 0
    )
    assert K % BLOCK_K == 0

    K_ITERS = K // BLOCK_K

    N_TILES_A = BLOCK_M // 64
    N_TILES_B = BLOCK_N // 128
    N_ACCUMS = N_TILES_A * N_TILES_B
    assert N_ACCUMS > 0

    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2

    N_LDS_STEPS_A = LDS_BLOCK_M // 64
    N_LDS_STEPS_B = LDS_BLOCK_N // 64
    N_LDS_ROUNDS = max(N_LDS_STEPS_A, N_LDS_STEPS_B)

    # half size
    a_lds_size = LDS_BLOCK_M * BLOCK_K
    b_lds_size = LDS_BLOCK_N * BLOCK_K

    _layout_tag = "bpreshuffle" if b_preshuffled else "rowmajor"
    _kname = f"kda_nopre_{_layout_tag}_8w_t{tile_m}h{h0}_{BLOCK_M}x{BLOCK_N}x{BLOCK_K}_{waves_per_eu}x{xcd_swizzle}_k{K}"
    # 16-row fragments of the tile in each LDS half (half 1 starts at tile row 16 * h0); in half h, wave_m 0 takes
    # NC[h] + NX[h] fragments and wave_m 1 takes NC[h], so the two waves of one SIMD cover each fragment row once.
    HF = (h0, tile_m // 16 - h0)
    NC = (HF[0] // 2, HF[1] // 2)
    NX = (HF[0] % 2, HF[1] % 2)
    assert BLOCK_M == 256 and HF[0] <= 8 and HF[1] <= 8 and min(NC) >= 1

    @fx.struct
    class SharedStorage:
        A_lds_cur_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_cur_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_next_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_next_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        B_lds_cur_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_cur_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_next_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_next_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        SA_lds: fx.Array[fx.Float32, BLOCK_M, 16]
        SB_lds: fx.Array[fx.Float32, BLOCK_N, 16]

    @flyc.kernel(name=_kname, known_block_size=[512, 1, 1])
    def kernel_gemm(
        A: fx.Tensor,
        B_T: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        C: fx.Tensor,
    ):
        F8_IR_t = fx.Float8E4M3FN.ir_type

        n_blocks = ceildiv(c_n, BLOCK_N)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        a_cur0 = lds.A_lds_cur_0
        a_cur1 = lds.A_lds_cur_1
        a_next0 = lds.A_lds_next_0
        a_next1 = lds.A_lds_next_1
        b_cur0 = lds.B_lds_cur_0
        b_cur1 = lds.B_lds_cur_1
        b_next0 = lds.B_lds_next_0
        b_next1 = lds.B_lds_next_1

        lane_id = fx.thread_idx.x % 64
        wave_id = fx.thread_idx.x // 64
        wave_m = wave_id // 4
        wave_n = wave_id % 4
        if const_expr(xcd_swizzle > 0):
            block_m, block_n = _xcd_swizzle_any(
                ceildiv(c_m, tile_m), n_blocks, wgm=xcd_swizzle
            )
        else:
            block_m, block_n = split_row_major_2d(fx.block_idx.x, n_blocks)

        A0_gl_offset = (block_m * tile_m) * K
        A1_gl_offset = (block_m * tile_m + HF[0] * 16) * K
        B_K_STEP = (2 * 1024) if b_preshuffled else BLOCK_K
        B0_gl_offset = (block_n * BLOCK_N) * K
        B1_gl_offset = (block_n * BLOCK_N + LDS_BLOCK_N) * K

        gA = make_fp8_buffer_tensor(A, F8_IR_t)
        gB = make_fp8_buffer_tensor(B_T, F8_IR_t)
        a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
        b_div = fx.logical_divide(gB, fx.make_layout(1, 1))

        gl_off_a = compute_global_swizzle(
            lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=False
        )
        gl_off_b = compute_global_swizzle(
            lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=b_preshuffled, pair_rows=True
        )

        mfma = Mfma16x16x128(N_TILES_A, N_TILES_B)
        mfma_h = [Mfma16x16x128(NC[h], N_TILES_B) for h in range_constexpr(2)]
        wave_m_u = fx.Int32(rocdl.readfirstlane(fx.Int32.ir_type, wave_m))

        a_g2s = G2SLoader(a_div, gl_off_a, N_LDS_STEPS_A, F8_IR_t, wave_id)
        # An A half the tile does not fill loads only its own rows: its second step masks off the other lanes.
        a_g2s_h = [G2SLoaderRows(a_div, lane_id, wave_id, K, HF[h] * 16, F8_IR_t) if HF[h] < 8 else a_g2s
                   for h in range_constexpr(2)]

        def a_load(h, dst, off):
            ld = a_g2s_h[h]
            if const_expr(isinstance(ld, G2SLoaderRows)):
                ld.load_step(dst, off, 0)

                def second():
                    ld.load_step(dst, off, 1)

                if lane_id < ld.rpw * 8:
                    second()
            else:
                ld.load(dst, off)

        b_g2s = G2SLoader(b_div, gl_off_b, N_LDS_STEPS_B, F8_IR_t, wave_id)
        a_s2r_h = [S2RLoader(wave_m, NC[h], row_base=wave_m * ((NC[h] + NX[h]) * 16)) for h in range_constexpr(2)]
        ax_s2r_h = [S2RLoader(0, 1, row_base=NC[h] * 16) for h in range_constexpr(2)]
        b_s2r = S2RLoader(wave_n, N_TILES_B)
        store_c = StoreC(A_scale, B_scale, C, c_m, c_n, mfma.idx, N_TILES_A, N_TILES_B)

        # 2x2 config of 4x2 (instead of 4x4 in 4wave) 16x16 sub-tiles
        c00_frag = [mfma.zero_value] * (NC[0] * N_TILES_B)
        c01_frag = [mfma.zero_value] * (NC[0] * N_TILES_B)
        c10_frag = [mfma.zero_value] * (NC[1] * N_TILES_B)
        c11_frag = [mfma.zero_value] * (NC[1] * N_TILES_B)
        # wave_m 0's extra fragment row of a half: its accumulators live in register tensors updated in place under a
        # wave-uniform branch, so wave_m 1 issues no MFMA for it.
        cx_t = [[[fx.make_rmem_tensor(4, fx.Float32) for _ in range_constexpr(N_TILES_B)] for _ in range_constexpr(2)]
                for _ in range_constexpr(2)]
        for h in range_constexpr(2):
            if const_expr(NX[h]):
                for q in range_constexpr(2):
                    for j in range_constexpr(N_TILES_B):
                        cx_t[h][q][j].store(mfma.zero_value)

        def load_a(h, a_src):
            return a_s2r_h[h].load(a_src), (ax_s2r_h[h].load(a_src) if NX[h] else None)

        def extra_mfma(h, q, ax):
            def run(b_frags):
                def body():
                    af = mfma._make_operand_frag(ax[0])
                    for j in range_constexpr(N_TILES_B):
                        fx.gemm(mfma.atom, cx_t[h][q][j], af, b_frags[j], cx_t[h][q][j])
                if wave_m_u == 0:
                    body()
            return run if NX[h] else None

        # The tile's row and column scales go to LDS by DMA now (waves 0-3: rows, 4-7: columns), so the epilogue
        # reads them from LDS instead of waiting on global loads after the last MFMA.
        sc_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS32b(), 32)
        sc_ptr_t = fx.PointerType.get(fx.Float32.ir_type, 2, 256)
        if wave_id < 4:
            sc_base = fx.Int32(fx.ptrtoint(lds.SA_lds.ptr)) + fx.Int32(wave_id * 256)
            sc_dst = fx.make_view(fx.inttoptr(sc_ptr_t, sc_base), fx.make_layout(1, 1))
            fx.copy(sc_atom, fx.slice(store_c.sa_div, (None, fx.Int32(block_m * tile_m + wave_id * 64 + lane_id))), sc_dst)
        else:
            sc_base = fx.Int32(fx.ptrtoint(lds.SB_lds.ptr)) + fx.Int32((wave_id - 4) * 256)
            sc_dst = fx.make_view(fx.inttoptr(sc_ptr_t, sc_base), fx.make_layout(1, 1))
            fx.copy(sc_atom, fx.slice(store_c.sb_div, (None, fx.Int32(block_n * BLOCK_N + (wave_id - 4) * 64 + lane_id))), sc_dst)

        b_g2s.load(b_cur0, B0_gl_offset + 0 * B_K_STEP)
        a_load(0, a_cur0, A0_gl_offset + 0 * BLOCK_K)
        b_g2s.load(b_cur1, B1_gl_offset + 0 * B_K_STEP)
        a_load(1, a_cur1, A1_gl_offset + 0 * BLOCK_K)

        if wave_m == 1:
            rocdl.s_barrier()

        wait_barrier(N_LDS_STEPS_A + N_LDS_STEPS_B)

        b_g2s.load(b_next0, B0_gl_offset + 1 * B_K_STEP)
        a_load(0, a_next0, A0_gl_offset + 1 * BLOCK_K)
        b_g2s.load(b_next1, B1_gl_offset + 1 * B_K_STEP)

        wait_barrier(N_LDS_STEPS_A + 2 * N_LDS_STEPS_B)

        for k in range_constexpr(K_ITERS - 2):
            b0_frag = b_s2r.load(b_cur0, preshuffled=b_preshuffled)
            a0_frag, a0x = load_a(0, a_cur0)
            a_load(1, a_next1, A1_gl_offset + (k + 1) * BLOCK_K)
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()

            c00_frag = mfma_h[0].call(a0_frag, b0_frag, c00_frag, extra=extra_mfma(0, 0, a0x))

            b1_frag = b_s2r.load(b_cur1, preshuffled=b_preshuffled)
            b_g2s.load(b_cur0, B0_gl_offset + (k + 2) * B_K_STEP)
            # check variant: pre-MFMA rendezvous removed (8 -> 6 s_barrier per K step)

            c01_frag = mfma_h[0].call(a0_frag, b1_frag, c01_frag, extra=extra_mfma(0, 1, a0x))

            a1_frag, a1x = load_a(1, a_cur1)
            a_load(0, a_cur0, A0_gl_offset + (k + 2) * BLOCK_K)
            # check variant: pre-MFMA rendezvous removed (8 -> 6 s_barrier per K step)

            c10_frag = mfma_h[1].call(a1_frag, b0_frag, c10_frag, extra=extra_mfma(1, 0, a1x))

            b_g2s.load(b_cur1, B1_gl_offset + (k + 2) * B_K_STEP)
            wait_barrier(2 * N_LDS_STEPS_A + N_LDS_STEPS_B)

            c11_frag = mfma_h[1].call(a1_frag, b1_frag, c11_frag, extra=extra_mfma(1, 1, a1x))

            # Swap cur and next
            a_cur0, a_next0 = a_next0, a_cur0
            a_cur1, a_next1 = a_next1, a_cur1
            b_cur0, b_next0 = b_next0, b_cur0
            b_cur1, b_next1 = b_next1, b_cur1

        # Step k = K_ITERS - 2
        k = K_ITERS - 2
        b0_frag = b_s2r.load(b_cur0, preshuffled=b_preshuffled)
        a0_frag, a0x = load_a(0, a_cur0)
        wait_barrier(0)

        c00_frag = mfma_h[0].call(a0_frag, b0_frag, c00_frag, extra=extra_mfma(0, 0, a0x))

        b1_frag = b_s2r.load(b_cur1, preshuffled=b_preshuffled)
        rocdl.s_barrier()

        c01_frag = mfma_h[0].call(a0_frag, b1_frag, c01_frag, extra=extra_mfma(0, 1, a0x))

        a1_frag, a1x = load_a(1, a_cur1)
        # Main loop prefetches a_next1 one step behind; issue the final
        # K_ITERS - 1 tile here, otherwise c10 / c11 read stale A1 data.
        a_load(1, a_next1, A1_gl_offset + (K_ITERS - 1) * BLOCK_K)
        rocdl.s_barrier()

        c10_frag = mfma_h[1].call(a1_frag, b0_frag, c10_frag, extra=extra_mfma(1, 0, a1x))

        b0_frag = b_s2r.load(b_next0, preshuffled=b_preshuffled)
        rocdl.s_barrier()

        c11_frag = mfma_h[1].call(a1_frag, b1_frag, c11_frag, extra=extra_mfma(1, 1, a1x))
        # Swap cur and next
        a_cur0, a_next0 = a_next0, a_cur0
        a_cur1, a_next1 = a_next1, a_cur1
        b_cur0, b_next0 = b_next0, b_cur0
        b_cur1, b_next1 = b_next1, b_cur1

        # Step k = K_ITERS - 1
        k = K_ITERS - 1
        a0_frag, a0x = load_a(0, a_cur0)
        wait_barrier(0)

        c00_frag = mfma_h[0].call(a0_frag, b0_frag, c00_frag, extra=extra_mfma(0, 0, a0x))

        b1_frag = b_s2r.load(b_cur1, preshuffled=b_preshuffled)
        rocdl.s_barrier()

        c01_frag = mfma_h[0].call(a0_frag, b1_frag, c01_frag, extra=extra_mfma(0, 1, a0x))

        a1_frag, a1x = load_a(1, a_cur1)
        rocdl.s_barrier()

        rocdl.s_setprio(1)
        c10_frag = mfma_h[1].call(a1_frag, b0_frag, c10_frag, extra=extra_mfma(1, 0, a1x), set_prio=False)
        c11_frag = mfma_h[1].call(a1_frag, b1_frag, c11_frag, extra=extra_mfma(1, 1, a1x), set_prio=False)
        rocdl.s_setprio(0)
        if wave_m == 0:
            rocdl.s_barrier()

        # Scale and store back to gmem
        wave_n_offset = wave_n * (N_TILES_B * 16)
        tile_row = block_m * tile_m
        base_col = block_n * BLOCK_N + wave_n_offset
        for h in range_constexpr(2):
            r_off = h * HF[0] * 16 + wave_m * ((NC[h] + NX[h]) * 16)
            for qb in range_constexpr(2):
                frag = (c00_frag, c01_frag, c10_frag, c11_frag)[h * 2 + qb]
                store_c.store_pairs_lds(frag, tile_row + r_off, base_col + qb * LDS_BLOCK_N, r_off,
                                        wave_n_offset + qb * LDS_BLOCK_N, lds.SA_lds.ptr, lds.SB_lds.ptr, n_tiles_a=NC[h])

        def store_extra(h):
            x_off = h * HF[0] * 16 + NC[h] * 16
            for qb in range_constexpr(2):
                vals = [cx_t[h][qb][j].load().ir_value() for j in range_constexpr(N_TILES_B)]
                store_c.store_pairs_lds(vals, tile_row + x_off, base_col + qb * LDS_BLOCK_N, x_off,
                                        wave_n_offset + qb * LDS_BLOCK_N, lds.SA_lds.ptr, lds.SB_lds.ptr, n_tiles_a=1)

        def store_extras():
            for h in range_constexpr(2):
                if const_expr(NX[h]):
                    store_extra(h)

        if const_expr(NX[0] or NX[1]):
            if wave_m_u == 0:
                store_extras()

    @flyc.jit
    def launch_gemm(
        A: fx.Tensor,
        B_T: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        grid_x = ceildiv(c_m, tile_m) * ceildiv(c_n, BLOCK_N)
        kernel_gemm(
            A,
            B_T,
            c_m,
            c_n,
            A_scale,
            B_scale,
            C,
            value_attrs={
                "rocdl.waves_per_eu": waves_per_eu,
                "rocdl.flat_work_group_size": "512,512",
            },
        ).launch(grid=(grid_x, 1, 1), block=(512, 1, 1), stream=stream)

    # Kernel-argument preload for the leading arguments (operands, then m and n): with these tensor arguments the
    # backend preloads A's pointer into SGPRs and loads the rest from the kernarg segment.
    launch_gemm.compile_hints.setdefault("llvm_options", {}).update(
        {"amdgpu-kernarg-preload": True, "amdgpu-kernarg-preload-count": 16}
    )
    return set_slp_vectorize_once_used(launch_gemm, False)
