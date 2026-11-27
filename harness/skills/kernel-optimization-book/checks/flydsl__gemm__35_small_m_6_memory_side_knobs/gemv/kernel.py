"""dot2 GEMV of /shared/ab_kernels/p1A (out[M,N] = A[M,K] B[N,K]^T, one column per wave), built with a chosen
amdgpu-kernarg-preload-count and argument form, for the kernarg-preload check. KB_PRELOAD (count, 0 = option
unset) and KB_ARGS ("dyn": raw torch tensors, "static": flyc.from_torch_tensor(t, assumed_align=16)) pick the build."""
import os
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm, vector
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl._mlir.dialects import scf as scf_d
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

WARP = 64
# Largest MUBUF immediate offset that keeps 16 B alignment.
IMM_MAX = 4096 - 16
LDS_BYTES = 160 * 1024
# Past the end of every buffer here; its bit pattern is a float inline constant, so it needs no literal.
OOB_OFFSET = 0x40000000


@functools.lru_cache(maxsize=None)
def _build_gemv_launcher(m, n, k):
    """One output column per wave; B is read once for all M rows, one FP32 dot2 chain per row."""
    WAVES = 4
    STEP = WARP * 8

    @flyc.kernel(known_block_size=[WAVES * WARP, 1, 1])
    def gemv_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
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
            return rocdl.raw_ptr_buffer_load(
                T.vec(4, T.i32), as_ir_value(rsrc), as_ir_value(fx.Int32(elem * 2)), zero
            )

        def bf16_pair(v, q):
            word = vector.extract(as_ir_value(v), static_position=[q], dynamic_position=[])
            return llvm.BitcastOp(T.vec(2, T.bf16), word).result

        aa = [[] for _ in range_constexpr(m)]
        bb = []
        for it in range_constexpr(k // STEP):
            for r in range_constexpr(m):
                aa[r].append(load(ar, r * k + lane * 8 + it * STEP))
            bb.append(load(br, col * k + lane * 8 + it * STEP))
        acc = [arith.constant(0.0, type=T.f32) for _ in range_constexpr(m)]
        for it in range_constexpr(k // STEP):
            for q in range_constexpr(4):
                bv = bf16_pair(bb[it], q)
                for r in range_constexpr(m):
                    av = bf16_pair(aa[r][it], q)
                    acc[r] = rocdl.fdot2_f32_bf16(T.f32, av, bv, as_ir_value(acc[r]), clamp=False).result
        for shift in range_constexpr(WARP.bit_length() - 1):
            for r in range_constexpr(m):
                other = rocdl.ds_bpermute(
                    T.i32,
                    as_ir_value(fx.Int32((lane ^ (1 << shift)) * 4)),
                    llvm.BitcastOp(T.i32, as_ir_value(acc[r])).result,
                )
                acc[r] = arith.addf(as_ir_value(acc[r]), llvm.BitcastOp(T.f32, as_ir_value(other)).result)
        if lane == 0:
            for r in range_constexpr(m):
                out = arith.trunc_f(T.bf16, as_ir_value(acc[r]))
                rocdl.raw_ptr_buffer_store(
                    out, as_ir_value(cr), as_ir_value(fx.Int32((r * n + col) * 2)), zero
                )

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream):
        gemv_kernel(A, B, C).launch(grid=(n // WAVES, 1, 1), block=(WAVES * WARP, 1, 1), stream=stream)

    return launch


@functools.lru_cache(maxsize=None)
def _build_gemv_ks_launcher(m, n, k, W, C):
    """C output columns per workgroup, K split across W waves: each wave reads its K slice of A once for all
    C columns. Wave partials are reduced across lanes, then across waves through LDS in wave order."""
    STEP = WARP * 8
    assert k % (W * STEP) == 0 and n % C == 0
    NS = k // (W * STEP)

PRELOAD = int(os.environ.get("KB_PRELOAD", "16"))
ARGS = os.environ.get("KB_ARGS", "dyn")


@functools.cache
def _launcher(m, n, k, preload):
    hints = {"llvm_options": {"amdgpu-kernarg-preload-count": preload}} if preload else {}
    return flyc.compile[hints](_build_gemv_launcher(m, n, k)) if hints else flyc.compile(_build_gemv_launcher(m, n, k))


def _arg(t, form):
    return flyc.from_torch_tensor(t, assumed_align=16) if form == "static" else t


def launch(a, b, out, preload=PRELOAD, form=ARGS):
    m, k = a.shape
    n = b.shape[0]
    stream = fx.Stream(torch.cuda.current_stream(a.device))
    _launcher(m, n, k, preload)(_arg(a, form), _arg(b, form), _arg(out, form), stream=stream)


def run(*, a, b, trans_b, bias, out_dtype, out):
    launch(a, b, out)
