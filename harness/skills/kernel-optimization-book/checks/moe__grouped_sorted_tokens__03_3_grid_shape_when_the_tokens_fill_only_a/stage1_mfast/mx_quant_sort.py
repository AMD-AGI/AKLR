"""MXFP8 quant of the stage-1 input with its e8m0 scales written in sorted-row order (FlyDSL).

One workgroup per sorted row: a row is quantized to e4m3 under one power-of-two scale per 32 values (the least power
of two not below amax / 448) and its scales go to the 32-row tiled sorted-scale layout the GEMM reads, the scale
columns padded to a multiple of 8. For stage 1 the row is the route's token, and every route of a token writes the
same bytes to ``out[token]``; for stage 2 (``per_route``) it is the route's own row ``token * topk + slot``. The
caller zeroes the scale buffer, so padding rows and padding columns stay zero.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Int32, T

from .mx_types import MX_DEFAULT_ROUND_MODE as _DEFAULT_MODE
from .mx_types import MxDtypeInt as _D
from .quant_utils import emit_mx_e8m0_scale

BLOCK_THREADS = 256
VEC = 8  # bf16 per thread per pass: one 16-byte load
QUANT_LANES = 32 // VEC  # threads sharing one 32-value scale


def _p(p, dtype):
    return fx.recast_iter(dtype, p)


def _vec4(p, offset):
    """16 bytes at dword ``offset`` (a multiple of 4) as four i32."""
    view = fx.make_view(_p(p, fx.Int32), fx.make_layout((4, 268435456), (1, 4)))
    buf = fx.rocdl.make_buffer_tensor(view)
    reg = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.Int32)
    fx.copy_atom_call(atom, fx.slice(buf, (None, offset >> 2)), reg)
    return fx.Vector(reg.load())


def build_mx_quant_sort_module(cols: int, per_route: bool = False, topk: int = 1):
    """A launcher quantizing ``cols``-wide bf16 rows to MXFP8 with sorted-row e8m0 scales."""
    assert cols % 32 == 0, f"cols={cols} must be a multiple of 32"
    scale_cols = cols // 32
    passes = (cols + BLOCK_THREADS * VEC - 1) // (BLOCK_THREADS * VEC)
    tile_bytes = (scale_cols + 7) // 8 * 8 * 32

    @flyc.kernel
    def mx_quant_sort_kernel(
        x: fx.Pointer,
        out_buf: fx.Pointer,
        out_scale_sorted: fx.Pointer,
        sorted_ids: fx.Pointer,
        num_valid_ids: fx.Pointer,
        token_num: Int32,
    ):
        row = fx.Int32(fx.gpu.block_idx.x)
        tid = fx.Int32(fx.gpu.thread_idx.x)
        scale_i8 = fx.inttoptr(
            fx.PointerType.get(T.i8, address_space=fx.AddressSpace.Global, alignment=1),
            fx.Int64(fx.ptrtoint(out_scale_sorted)),
        )
        packed = _p(sorted_ids, fx.Int32)[row]
        token = packed & 0xFFFFFF
        valid = (row < _p(num_valid_ids, fx.Int32)[0]) & (token < token_num)
        if const_expr(per_route):
            slot = packed >> 24
            valid = valid & (slot < topk)
            src = token * topk + slot
        else:
            src = token
        safe_src = valid.select(src, fx.Int32(0))

        for pass_idx in range_constexpr(passes):
            col0 = tid * VEC + pass_idx * (BLOCK_THREADS * VEC)
            in_cols = col0 < cols
            words = _vec4(x, safe_src * (cols // 2) + in_cols.select(col0, fx.Int32(0)) // 2)
            v = words.bitcast(fx.BFloat16).extf(T.vec(VEC, T.f32))
            vals = [fx.Float32(v[i]) for i in range_constexpr(VEC)]
            amax = fx.Float32(0.0)
            for i in range_constexpr(VEC):
                amax = amax.maximumf(fx.math.absf(vals[i]))
            for dist in (1, 2):
                amax = amax.maximumf(amax.shuffle_xor(fx.Int32(dist), fx.Int32(64)))
            e8m0 = fx.Int32(emit_mx_e8m0_scale(amax.ir_value(), mode=_DEFAULT_MODE, dtype=_D.FP8_E4M3))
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
                if valid & in_cols:
                    _p(out_buf, fx.Int32)[src * (cols // 4) + col0 // 4 + w] = both
            if valid & in_cols & ((col0 & 31) == 0):
                s = col0 >> 5
                offset = (
                    (row >> 5) * tile_bytes
                    + (s >> 3) * 256
                    + (s & 3) * 64
                    + (row & 15) * 4
                    + ((s >> 2) & 1) * 2
                    + ((row >> 4) & 1)
                )
                scale_i8[offset] = e8m0.to(fx.Int8)

    @flyc.jit
    def launch_mx_quant_sort(
        x: fx.Pointer,
        out_buf: fx.Pointer,
        out_scale_sorted: fx.Pointer,
        sorted_ids: fx.Pointer,
        num_valid_ids: fx.Pointer,
        token_num: fx.Int32,
        num_sorted_rows: fx.Int32,
        stream: fx.Stream,
    ):
        ctx = CompilationContext.get_current()
        with ir.InsertionPoint(ctx.gpu_module_body):
            pass
        mx_quant_sort_kernel(x, out_buf, out_scale_sorted, sorted_ids, num_valid_ids, token_num).launch(
            grid=(fx.Int64(num_sorted_rows), 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    return launch_mx_quant_sort
