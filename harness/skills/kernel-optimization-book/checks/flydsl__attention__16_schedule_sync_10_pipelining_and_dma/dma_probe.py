"""Probe kernel for flydsl/attention.md line 206: which cache bits each FlyDSL LDS-DMA spelling puts on the
instruction. One block of one wave: each lane DMAs BYTES bytes of `src` into LDS (lane-contiguous), the block
syncs, each lane reads its bytes back from LDS and stores them to `out`. MODE picks the DMA spelling:
  atom128 / atom32        fx.copy with rocdl.BufferCopyLDS128b() / BufferCopyLDS32b()
  async128                fx.copy with rocdl.cdna4.BufferLoadAsyncLDS128b()  (+ asyncmark / wait_asyncmark(0))
  gasync128               fx.copy with rocdl.cdna4.GlobalLoadAsyncLDS128b()  (+ asyncmark / wait_asyncmark(0))
  raw_none                rocdl.raw_ptr_buffer_load_lds(..., aux omitted)
  raw_int_<n>             ... aux=<python int n>
  raw_attr_<n>            ... aux=ir.IntegerAttr.get(T.i32, n)
  raw_fx_<n>              ... aux=fx.Int32(n)
  raw_arith_<n>           ... aux=arith.constant(n, type=T.i32)   (an MLIR Value, not an Attribute)
"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler import from_c_void_p
from flydsl.expr import arith, const_expr, gpu, rocdl
from flydsl.expr.rocdl import cdna4
from flydsl.expr.typing import T


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _resource(ptr, nbytes):
    addr = fx.Int64(fx.ptrtoint(ptr))
    base = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr"), _raw(addr)).result
    return rocdl.MakeBufferRsrcOp(
        ir.Type.parse("!llvm.ptr<8>"), base, _raw(arith.constant(0, type=T.i16)),
        _raw(arith.constant(nbytes, type=T.i64)), _raw(arith.constant((7 << 12) | (4 << 15), type=T.i32))).result


def nbytes_of(mode):
    return 4 if mode == "atom32" else 16


@functools.cache
def build(mode):
    B = nbytes_of(mode)
    total = 64 * B
    words = total // 4

    @fx.struct
    class Storage:
        buf: fx.Array[fx.Int32, words, 16]

    @flyc.kernel(known_block_size=[64, 1, 1])
    def probe(SRC_T: fx.Tensor, SRC: fx.Pointer, OUT: fx.Pointer):
        tid = fx.thread_idx.x
        shared = fx.SharedAllocator().allocate(Storage).peek()
        lds_base = fx.Int32(fx.ptrtoint(shared.buf.ptr))
        orr = _resource(OUT, total)
        if const_expr(mode.startswith("raw")):
            sr = _resource(SRC, total)
            wave_lds = rocdl.readfirstlane(T.i32, _raw(lds_base))
            lptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), wave_lds).result
            kind = mode.split("_")[1]
            n = int(mode.split("_")[2]) if kind != "none" else 0
            kw = {}
            if kind == "int":
                kw["aux"] = n
            elif kind == "attr":
                kw["aux"] = ir.IntegerAttr.get(T.i32, n)
            elif kind == "fx":
                kw["aux"] = fx.Int32(n)
            elif kind == "arith":
                kw["aux"] = arith.constant(n, type=T.i32)
            rocdl.raw_ptr_buffer_load_lds(sr, lptr, _raw(fx.Int32(B)), _raw(fx.Int32(tid * B)),
                                          _raw(fx.Int32(0)), _raw(fx.Int32(0)), **kw)
        else:
            if const_expr(mode == "atom128"):
                atom = fx.make_copy_atom(rocdl.BufferCopyLDS128b(), 128)
            elif const_expr(mode == "atom32"):
                atom = fx.make_copy_atom(rocdl.BufferCopyLDS32b(), 32)
            elif const_expr(mode == "async128"):
                atom = fx.make_copy_atom(cdna4.BufferLoadAsyncLDS128b(), 128)
            else:
                atom = fx.make_copy_atom(cdna4.GlobalLoadAsyncLDS128b(), 128)
            if const_expr(mode == "gasync128"):
                g = SRC_T
            else:
                g = fx.rocdl.make_buffer_tensor(SRC_T, max_size=False)
            gdiv = fx.logical_divide(g, fx.make_layout(1, 1))
            src = fx.slice(gdiv, (None, fx.Int32(tid * B)))
            lptr_t = fx.PointerType.get(T.i8, 2, 512)
            dst = fx.make_view(fx.inttoptr(lptr_t, lds_base), fx.make_layout(1, 1))
            if const_expr(mode in ("async128", "gasync128")):
                fx.copy(atom, src, dst)
                rocdl.asyncmark()
                rocdl.wait_asyncmark(0)
            else:
                fx.copy(atom, src, dst)
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        vt = T.vec(B // 4, T.i32) if B > 4 else T.i32
        rd = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), _raw(lds_base + tid * B)).result
        got = llvm.LoadOp(vt, rd, alignment=B).result
        rocdl.raw_ptr_buffer_store(got, orr, _raw(fx.Int32(tid * B)), _raw(fx.Int32(0)),
                                   aux=ir.IntegerAttr.get(T.i32, 0))

    @flyc.jit
    def launch(SRC_T: fx.Tensor, SRC: fx.Pointer, OUT: fx.Pointer, stream: fx.Stream):
        probe(SRC_T, SRC, OUT).launch(grid=(1,), block=(64,), stream=stream)

    src0 = torch.zeros(total, dtype=torch.uint8, device="cuda")
    p = lambda t: from_c_void_p(fx.Int32, t.data_ptr(), assumed_align=16)
    compiled = flyc.compile(launch, src0, p(src0), p(src0), fx.Stream(torch.cuda.current_stream()))

    def call(src, out):
        compiled(src, p(src), p(out), fx.Stream(torch.cuda.current_stream()))

    return call
