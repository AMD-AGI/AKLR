"""A bf16 GEMV out[1, n] = a[1, k] times b[n, k] transposed (p1A's dot2 GEMV, /shared/ab_kernels/p1A), with the
number of K steps of 512 it reads as a knob, reachable through three channels: a closure int, a closure dict and a
module global. A kernel built with fewer steps than k // 512 reads less of B and cannot be correct: it is the
"variant that cannot work" of the check beside this folder."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm, vector
from flydsl.expr import arith, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

WARP = 64
WAVES = 4
STEP = WARP * 8

# the module-global channel: the kernel reads this when it is traced
STEPS_G = 14


def _body(A, B, C, n, k, steps):
    Ab = fx.rocdl.make_buffer_tensor(A)
    Bb = fx.rocdl.make_buffer_tensor(B)
    Cb = fx.rocdl.make_buffer_tensor(C)
    ar = fx.rocdl.get_buffer_rsrc(fx.get_iter(Ab))
    br = fx.rocdl.get_buffer_rsrc(fx.get_iter(Bb))
    cr = fx.rocdl.get_buffer_rsrc(fx.get_iter(Cb))
    zero = arith.constant(0, type=T.i32)
    tid = fx.thread_idx.x
    lane = tid % WARP
    col = fx.block_idx.x * WAVES + tid // WARP

    def load(rsrc, elem):
        return rocdl.raw_ptr_buffer_load(T.vec(4, T.i32), as_ir_value(rsrc), as_ir_value(fx.Int32(elem * 2)), zero)

    def bf16_pair(v, q):
        word = vector.extract(as_ir_value(v), static_position=[q], dynamic_position=[])
        return llvm.BitcastOp(T.vec(2, T.bf16), word).result

    aa, bb = [], []
    for it in range_constexpr(steps):
        aa.append(load(ar, lane * 8 + it * STEP))
        bb.append(load(br, col * k + lane * 8 + it * STEP))
    acc = arith.constant(0.0, type=T.f32)
    for it in range_constexpr(steps):
        for q in range_constexpr(4):
            acc = rocdl.fdot2_f32_bf16(T.f32, bf16_pair(aa[it], q), bf16_pair(bb[it], q), as_ir_value(acc),
                                       clamp=False).result
    for shift in range_constexpr(WARP.bit_length() - 1):
        other = rocdl.ds_bpermute(T.i32, as_ir_value(fx.Int32((lane ^ (1 << shift)) * 4)),
                                  llvm.BitcastOp(T.i32, as_ir_value(acc)).result)
        acc = arith.addf(as_ir_value(acc), llvm.BitcastOp(T.f32, as_ir_value(other)).result)
    return acc, cr, col, lane, zero


def _store(acc, cr, col, zero):
    rocdl.raw_ptr_buffer_store(arith.trunc_f(T.bf16, as_ir_value(acc)), as_ir_value(cr),
                               as_ir_value(fx.Int32(col * 2)), zero)


def build_int(n, k, steps):
    """steps as a closure int"""

    @flyc.kernel(known_block_size=[WAVES * WARP, 1, 1])
    def gemv_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        acc, cr, col, lane, zero = _body(A, B, C, n, k, steps)
        if lane == 0:
            _store(acc, cr, col, zero)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream):
        gemv_kernel(A, B, C).launch(grid=(n // WAVES, 1, 1), block=(WAVES * WARP, 1, 1), stream=stream)

    return launch


def build_dict(n, k, cfg):
    """steps as cfg["steps"], a closure dict"""

    @flyc.kernel(known_block_size=[WAVES * WARP, 1, 1])
    def gemv_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        acc, cr, col, lane, zero = _body(A, B, C, n, k, cfg["steps"])
        if lane == 0:
            _store(acc, cr, col, zero)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream):
        gemv_kernel(A, B, C).launch(grid=(n // WAVES, 1, 1), block=(WAVES * WARP, 1, 1), stream=stream)

    return launch


@functools.cache
def build_global(n, k):
    """steps as the module global STEPS_G, one launcher a process (as a kernel module's functools.cache keeps it)"""

    @flyc.kernel(known_block_size=[WAVES * WARP, 1, 1])
    def gemv_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        acc, cr, col, lane, zero = _body(A, B, C, n, k, STEPS_G)
        if lane == 0:
            _store(acc, cr, col, zero)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream):
        gemv_kernel(A, B, C).launch(grid=(n // WAVES, 1, 1), block=(WAVES * WARP, 1, 1), stream=stream)

    return launch


def runner(launch):
    """A kernel entry (AKLR's GEMM signature) calling one launcher"""

    def run(*, a, b, trans_b, bias, out_dtype, out):
        launch(a, b, out, fx.Stream(torch.cuda.current_stream(a.device)))

    return run


_full = functools.cache(build_int)


def run(*, a, b, trans_b, bias, out_dtype, out):
    m, k = a.shape
    runner(_full(b.shape[0], k, k // STEP))(a=a, b=b, trans_b=trans_b, bias=bias, out_dtype=out_dtype, out=out)
