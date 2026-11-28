"""LDS-read-bound probe kernel for line 114: BLOCKS workgroups of 256 threads; each thread stores 16 bytes to LDS,
then READS times loads 16 bytes (vector<4xi32>) at byte  ((tid * STRIDE + i * 16 * 7) mod 4096) + off  (off a
runtime kernel argument, 0 at run time, so the address is not provably 16-byte aligned), adds them and writes one
word. ALIGN is the alignment the llvm.load carries (4: ds_read2_b32 x 2, 16: ds_read_b128)."""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import T


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


@functools.cache
def build(align, stride=16, reads=64, blocks=2048):
    @fx.struct
    class S:
        buf: fx.Array[fx.Int32, 2048, 16]

    @flyc.kernel(known_block_size=[256, 1, 1])
    def k(X: fx.Tensor, Y: fx.Tensor, off: fx.Int32):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        sh = fx.SharedAllocator().allocate(S).peek()
        b = fx.recast_iter(fx.Int32, sh.buf.ptr)
        for j in range_constexpr(4):
            fx.ptr_store(fx.Int32(tid * 4 + j) + bid, fx.add_offset(b, tid * 4 + j))
        for j in range_constexpr(4):
            fx.ptr_store(fx.Int32(tid * 4 + j) ^ bid, fx.add_offset(b, 1024 + tid * 4 + j))
        gpu.barrier()
        base = fx.Int32(fx.ptrtoint(sh.buf.ptr))
        acc = None
        for i in range_constexpr(reads):
            byte = (tid * stride + i * 112) % 4096 + off
            p3 = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), _raw(base + byte)).result
            v = llvm.LoadOp(ir.VectorType.get([4], T.i32), p3, alignment=align).result
            acc = v if acc is None else llvm.AddOp(acc, v, llvm.IntegerOverflowFlags(0)).result
        w = fx.Vector(acc, dtype=fx.Int32)
        s = fx.Int32(w[0]) ^ fx.Int32(w[1]) ^ fx.Int32(w[2]) ^ fx.Int32(w[3])
        Y[bid * 256 + tid] = s

    @flyc.jit
    def launch(X: fx.Tensor, Y: fx.Tensor, off: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        k(X, Y, off).launch(grid=(blocks, 1, 1), block=(256, 1, 1), stream=stream)

    x = torch.zeros(16, dtype=torch.int32, device="cuda")
    y = torch.zeros(blocks * 256, dtype=torch.int32, device="cuda")

    def call():
        launch(x, y, 0, fx.Stream(torch.cuda.current_stream()))

    return call, y
