"""Probe kernels for flydsl/gemm.md line 438: every workgroup's thread 0 stores the dispatch id and the queue
pointer it reads, and the results of one llvm.cmpxchg (the word found, the swapped bit) on a word of its own."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import T

REC = 8  # i64 words per workgroup: dispatch id, queue ptr, cas found, cas swapped, cas2 found, cas2 swapped, word after


def _i64c(v):
    return std_arith.ConstantOp(T.i64, ir.IntegerAttr.get(T.i64, v)).result


def _gep(base, byte_off):
    return llvm.GEPOp(ir.Type.parse("!llvm.ptr<1>"), base, [byte_off], [-2147483648], T.i8, None).result


@functools.lru_cache(maxsize=None)
def build(grid):
    @flyc.kernel(known_block_size=[64, 1, 1])
    def probe(O: fx.Tensor, W: fx.Tensor):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        if tid == fx.Int32(0):
            did = llvm.call_intrinsic(T.i64, "llvm.amdgcn.dispatch.id", [], [], [])
            qp = llvm.call_intrinsic(ir.Type.parse("!llvm.ptr<4>"), "llvm.amdgcn.queue.ptr", [], [], [])
            qpi = llvm.PtrToIntOp(T.i64, qp).result
            optr = fx.to_llvm_ptr(fx.get_iter(O))
            wptr = fx.to_llvm_ptr(fx.get_iter(W))
            b64 = std_arith.ExtSIOp(T.i64, fx.arith.unwrap(fx.Int32(bid))).result
            base = std_arith.MulIOp(b64, _i64c(REC * 8)).result
            wp = _gep(wptr, std_arith.MulIOp(b64, _i64c(8)).result)
            # W[bid] was set to 7 by the host: the first swap expects 7 (swaps), the second expects 7 again (fails)
            r1 = llvm.cmpxchg(wp, _i64c(7), did, llvm.AtomicOrdering.monotonic, llvm.AtomicOrdering.monotonic,
                              syncscope="agent", alignment=8)
            r2 = llvm.cmpxchg(wp, _i64c(7), _i64c(99), llvm.AtomicOrdering.monotonic, llvm.AtomicOrdering.monotonic,
                              syncscope="agent", alignment=8)
            f1 = llvm.ExtractValueOp(T.i64, r1, [0]).result
            s1 = std_arith.ExtUIOp(T.i64, llvm.ExtractValueOp(T.bool if hasattr(T, "bool") else ir.IntegerType.get_signless(1), r1, [1]).result).result
            f2 = llvm.ExtractValueOp(T.i64, r2, [0]).result
            s2 = std_arith.ExtUIOp(T.i64, llvm.ExtractValueOp(ir.IntegerType.get_signless(1), r2, [1]).result).result
            after = llvm.LoadOp(T.i64, wp, alignment=8, ordering=llvm.AtomicOrdering.monotonic, syncscope="agent").result
            for j, v in enumerate((did, qpi, f1, s1, f2, s2, after)):
                off = std_arith.AddIOp(base, _i64c(8 * j)).result
                llvm.StoreOp(v, _gep(optr, off), alignment=8)

    @flyc.jit
    def launch(O: fx.Tensor, W: fx.Tensor, stream: fx.Stream):
        probe(O, W).launch(grid=(grid, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


def call(grid, stream=None):
    """One launch on `stream` (default: current); returns (O, W) tensors (not synchronized)."""
    s = stream or torch.cuda.current_stream()
    with torch.cuda.stream(s):
        O = torch.zeros(grid * REC, dtype=torch.int64, device="cuda")
        W = torch.full((grid,), 7, dtype=torch.int64, device="cuda")
        build(grid)(O, W, stream=fx.Stream(s))
    return O, W


def store_aux_builds(aux):
    """Build a kernel whose one store is rocdl RawPtrBufferStoreOp(..., aux=aux); returns None or the exception text."""
    try:
        @flyc.kernel(known_block_size=[64, 1, 1])
        def st(O: fx.Tensor):
            buf = rocdl.make_buffer_tensor(O, max_size=False, num_records_bytes=256)
            rsrc = fx.arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))
            off = fx.arith.unwrap(fx.Int32(fx.thread_idx.x) * fx.Int32(4))
            rocdl_d.RawPtrBufferStoreOp(fx.arith.unwrap(fx.Float32(1.5)), rsrc, off, fx.arith.unwrap(fx.Int32(0)),
                                        aux=aux() if callable(aux) else aux)

        @flyc.jit
        def launch(O: fx.Tensor, stream: fx.Stream):
            st(O).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

        O = torch.zeros(64, dtype=torch.float32, device="cuda")
        launch(O, stream=fx.Stream(torch.cuda.current_stream()))
        torch.cuda.synchronize()
        return None if bool((O == 1.5).all()) else "built but wrong output"
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"


def load_aux_builds(aux):
    """rocdl.raw_ptr_buffer_load (the FlyDSL wrapper) with aux=aux; returns None or the exception text."""
    try:
        @flyc.kernel(known_block_size=[64, 1, 1])
        def ld(I: fx.Tensor, O: fx.Tensor):
            buf = rocdl.make_buffer_tensor(I, max_size=False, num_records_bytes=256)
            rsrc = fx.arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))
            off = fx.arith.unwrap(fx.Int32(fx.thread_idx.x) * fx.Int32(4))
            v = rocdl.raw_ptr_buffer_load(T.f32, rsrc, off, fx.arith.unwrap(fx.Int32(0)), aux=aux)
            obuf = rocdl.make_buffer_tensor(O, max_size=False, num_records_bytes=256)
            orsrc = fx.arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(obuf)))
            rocdl_d.RawPtrBufferStoreOp(v, orsrc, off, fx.arith.unwrap(fx.Int32(0)),
                                        aux=ir.IntegerAttr.get(T.i32, 0))

        @flyc.jit
        def launch(I: fx.Tensor, O: fx.Tensor, stream: fx.Stream):
            ld(I, O).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

        I = torch.arange(64, dtype=torch.float32, device="cuda")
        O = torch.zeros(64, dtype=torch.float32, device="cuda")
        launch(I, O, stream=fx.Stream(torch.cuda.current_stream()))
        torch.cuda.synchronize()
        return None if bool((O == I).all()) else "built but wrong output"
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
