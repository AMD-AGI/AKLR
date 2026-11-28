"""MXFP8 quant of the stage-1 input, once per token, and its e8m0 scales laid out per sorted row (FlyDSL).

Two launches. The first quantizes each token row to e4m3 under one power-of-two scale per 32 values (the least power
of two not below amax / 448) and keeps the row's scales in a per-token table. The second writes those scales to the
32-row tiled sorted-scale layout the GEMM reads: each sorted row takes its token's scales, and a padding row zeros.
One dword of that layout holds scales s and s + 4 of rows r and r + 16, so each thread writes whole dwords.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import Int32, T

from .mx_types import MX_DEFAULT_ROUND_MODE as _DEFAULT_MODE
from .mx_types import MxDtypeInt as _D
from .quant_utils import emit_mx_e8m0_scale

BLOCK_THREADS = 256
VEC = 8  # bf16 per thread per pass: one 16-byte load


def _p(p, dtype):
    return fx.recast_iter(dtype, p)


def aligned_bytes(p, align=1):
    """``p`` as a global byte pointer known ``align``-byte aligned."""
    return fx.inttoptr(
        fx.PointerType.get(T.i8, address_space=fx.AddressSpace.Global, alignment=align),
        fx.Int64(fx.ptrtoint(p)),
    )


def _vec4(p, offset):
    """16 bytes at dword ``offset`` (a multiple of 4) as four i32."""
    view = fx.make_view(_p(p, fx.Int32), fx.make_layout((4, 268435456), (1, 4)))
    buf = fx.rocdl.make_buffer_tensor(view)
    reg = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.Int32)
    fx.copy_atom_call(atom, fx.slice(buf, (None, offset >> 2)), reg)
    return fx.Vector(reg.load())


def make_token_quant(cols: int):
    """The MXFP8 quant of one bf16 token row by one ``BLOCK_THREADS``-thread block: e4m3 values to ``out_q`` and its
    e8m0 scales to the per-token table ``token_scale``. Shared by the standalone kernel and the sort's p0 kernel,
    whose blocks past the scatter run it."""
    scale_cols = cols // 32
    passes = (cols + BLOCK_THREADS * VEC - 1) // (BLOCK_THREADS * VEC)

    @flyc.jit
    def emit_token_quant(x, out_q, token_scale, token, tid):
        scale_i8 = aligned_bytes(token_scale)
        for pass_idx in range_constexpr(passes):
            col0 = tid * VEC + pass_idx * (BLOCK_THREADS * VEC)
            in_cols = col0 < cols
            words = _vec4(
                x, token * (cols // 2) + in_cols.select(col0, fx.Int32(0)) // 2
            )
            v = words.bitcast(fx.BFloat16).extf(T.vec(VEC, T.f32))
            vals = [fx.Float32(v[i]) for i in range_constexpr(VEC)]
            amax = fx.Float32(0.0)
            for i in range_constexpr(VEC):
                amax = amax.maximumf(fx.math.absf(vals[i]))
            for dist in (1, 2):
                amax = amax.maximumf(amax.shuffle_xor(fx.Int32(dist), fx.Int32(64)))
            e8m0 = fx.Int32(
                emit_mx_e8m0_scale(
                    amax.ir_value(), mode=_DEFAULT_MODE, dtype=_D.FP8_E4M3
                )
            )
            inv_scale = ((fx.Int32(254) - e8m0) << fx.Int32(23)).bitcast(fx.Float32)
            for w in range_constexpr(VEC // 4):
                lo = fx.Int32(
                    rocdl.cvt_pk_fp8_f32(
                        T.i32,
                        (vals[4 * w] * inv_scale).ir_value(),
                        (vals[4 * w + 1] * inv_scale).ir_value(),
                        fx.Int32(0).ir_value(),
                        0,
                    )
                )
                both = fx.Int32(
                    rocdl.cvt_pk_fp8_f32(
                        T.i32,
                        (vals[4 * w + 2] * inv_scale).ir_value(),
                        (vals[4 * w + 3] * inv_scale).ir_value(),
                        lo.ir_value(),
                        1,
                    )
                )
                if in_cols:
                    _p(out_q, fx.Int32)[token * (cols // 4) + col0 // 4 + w] = both
            if in_cols & ((col0 & 31) == 0):
                scale_i8[token * scale_cols + (col0 >> 5)] = e8m0.to(fx.Int8)

    return emit_token_quant


def interleave_scale_dwords(row_lo, row_hi):
    """The four sorted-layout dwords of one 8-scale group of rows r (``row_lo``) and r + 16 (``row_hi``), each given
    as its two scale dwords: dword j holds scales j and j + 4 of both rows."""
    (a0, a1), (b0, b1) = row_lo, row_hi
    words = []
    for j in range_constexpr(4):
        sh = fx.Int32(8 * j)
        words.append(
            ((a0 >> sh) & 0xFF)
            | (((b0 >> sh) & 0xFF) << fx.Int32(8))
            | (((a1 >> sh) & 0xFF) << fx.Int32(16))
            | (((b1 >> sh) & 0xFF) << fx.Int32(24))
        )
    return words


def build_mx_quant_module(cols: int):
    """A launcher quantizing ``cols``-wide bf16 token rows to MXFP8, with e8m0 scales in sorted-row order."""
    assert (
        cols % 256 == 0
    ), f"cols={cols} must be a multiple of 256 (whole dwords of the scale layout)"
    scale_cols = cols // 32
    tile_bytes = scale_cols * 32  # scale_cols is a multiple of 8: no column padding
    group_items = 16 * (
        scale_cols // 8
    )  # (row pair, 8-scale group) items per 32-row tile
    group_passes = (group_items + BLOCK_THREADS - 1) // BLOCK_THREADS
    token_quant = make_token_quant(cols)

    @flyc.kernel
    def mx_token_quant_kernel(
        x: fx.Pointer, out_q: fx.Pointer, token_scale: fx.Pointer
    ):
        token_quant(
            x,
            out_q,
            token_scale,
            fx.Int32(fx.gpu.block_idx.x),
            fx.Int32(fx.gpu.thread_idx.x),
        )

    @flyc.kernel
    def mx_scale_scatter_kernel(
        token_scale: fx.Pointer,
        out_scale_sorted: fx.Pointer,
        sorted_ids: fx.Pointer,
        num_valid_ids: fx.Pointer,
        token_num: Int32,
    ):
        # one thread per (row pair rr / rr + 16, group q of 8 scales): two 8-byte scale reads, four whole dwords out
        tile = fx.Int32(fx.gpu.block_idx.x)
        tid = fx.Int32(fx.gpu.thread_idx.x)
        num_valid = _p(num_valid_ids, fx.Int32)[0]
        scale_w = _p(token_scale, fx.Int32)
        if tile * 32 < num_valid:
            for item_pass in range_constexpr(group_passes):
                item = tid + item_pass * BLOCK_THREADS
                if item < group_items:
                    rr = item & 15
                    q = item >> 4
                    halves = []
                    for half in range_constexpr(2):  # rows r and r + 16
                        row = tile * 32 + rr + half * 16
                        packed = _p(sorted_ids, fx.Int32)[
                            (row < num_valid).select(row, fx.Int32(0))
                        ]
                        token = packed & 0xFFFFFF
                        ok = (row < num_valid) & (token < token_num)
                        base = ok.select(token, fx.Int32(0)) * (scale_cols // 4) + q * 2
                        w0 = ok.select(scale_w[base], fx.Int32(0))
                        w1 = ok.select(scale_w[base + 1], fx.Int32(0))
                        halves.append((w0, w1))
                    out_base = (tile * tile_bytes + q * 256 + rr * 4) >> 2
                    for j, word in enumerate(interleave_scale_dwords(*halves)):
                        _p(out_scale_sorted, fx.Int32)[out_base + j * 16] = word

    @flyc.jit
    def launch_mx_quant(
        x: fx.Pointer,
        out_q: fx.Pointer,
        token_scale: fx.Pointer,
        out_scale_sorted: fx.Pointer,
        sorted_ids: fx.Pointer,
        num_valid_ids: fx.Pointer,
        token_num: fx.Int32,
        num_tiles: fx.Int32,
        stream: fx.Stream,
    ):
        ctx = CompilationContext.get_current()
        with ir.InsertionPoint(ctx.gpu_module_body):
            pass
        mx_token_quant_kernel(x, out_q, token_scale).launch(
            grid=(fx.Int64(token_num), 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream
        )
        mx_scale_scatter_kernel(
            token_scale, out_scale_sorted, sorted_ids, num_valid_ids, token_num
        ).launch(
            grid=(fx.Int64(num_tiles), 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream
        )

    return launch_mx_quant


def build_zero_module():
    """A launcher zeroing ``n_dwords`` dwords, one dword per thread."""

    @flyc.kernel
    def zero_dwords_kernel(buf: fx.Pointer, n_dwords: Int32):
        i = fx.Int32(fx.gpu.block_idx.x) * BLOCK_THREADS + fx.Int32(fx.gpu.thread_idx.x)
        if i < n_dwords:
            _p(buf, fx.Int32)[i] = fx.Int32(0)

    @flyc.jit
    def launch_zero(
        buf: fx.Pointer, n_dwords: fx.Int32, n_blocks: fx.Int32, stream: fx.Stream
    ):
        ctx = CompilationContext.get_current()
        with ir.InsertionPoint(ctx.gpu_module_body):
            pass
        zero_dwords_kernel(buf, n_dwords).launch(
            grid=(fx.Int64(n_blocks), 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream
        )

    return launch_zero
