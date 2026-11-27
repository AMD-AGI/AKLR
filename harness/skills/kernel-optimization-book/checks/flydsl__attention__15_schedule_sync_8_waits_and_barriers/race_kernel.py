"""Test kernel for flydsl/attention.md line 196 (E2): does a wave read LDS that another wave's LDS DMA fills
before the DMA landed, behind each of three syncs?

One workgroup of WAVES waves. Each thread writes a sentinel into its own 16-byte LDS slot, gpu.barrier(); then
each wave fills its own 64 x 16 B slice by one 16-byte-per-lane LDS DMA (rocdl.raw_ptr_buffer_load_lds, the
intrinsic, so the compiler sees it) from `src`; then SYNC; then each thread reads the slot of the same lane in the
NEXT wave's slice and stores it to `out`. A word of `out` that is not the source word is a read before the DMA
landed. SYNC:
  "gpu_barrier"   gpu.barrier()
  "lgkm_bare"     rocdl.s_waitcnt(lgkmcnt=0); rocdl.s_barrier()
  "vm_lgkm_bare"  rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0); rocdl.s_barrier()
ASM_DMA=True issues the same DMA as inline asm instead of the intrinsic.
VGPR=True instead issues an ordinary buffer_load_dwordx4 into VGPRs (no DMA) before SYNC and adds the loaded
value to the stored word after it: for reading which waits gpu.barrier() puts in front of its s_barrier then.
"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler import from_c_void_p
from flydsl.expr import arith, const_expr, gpu, rocdl
from flydsl.expr.typing import T

SENTINEL = -559038737  # 0xDEADBEEF


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _resource(ptr, nbytes):
    addr = fx.Int64(fx.ptrtoint(ptr))
    base = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr"), _raw(addr)).result
    return rocdl.MakeBufferRsrcOp(
        ir.Type.parse("!llvm.ptr<8>"), base, _raw(arith.constant(0, type=T.i16)),
        _raw(arith.constant(nbytes, type=T.i64)), _raw(arith.constant((7 << 12) | (4 << 15), type=T.i32))).result


@functools.cache
def build(sync, waves, blocks, vgpr=False, asm_dma=False):
    threads = waves * 64
    words = threads * 4
    nbytes = blocks * words * 4

    @fx.struct
    class Storage:
        buf: fx.Array[fx.Int32, words, 16]

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def race(OUT: fx.Pointer, SRC: fx.Pointer):
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = tid // 64
        bid = fx.block_idx.x
        shared = fx.SharedAllocator().allocate(Storage).peek()
        sp = shared.buf.ptr
        lds_base = fx.Int32(fx.ptrtoint(sp))
        sr = _resource(SRC, nbytes)
        orr = _resource(OUT, nbytes)
        v4 = T.vec(4, T.i32)
        sent = _raw(arith.constant_vector(SENTINEL, v4)) if hasattr(arith, "constant_vector") else None
        if sent is None:
            from flydsl._mlir.dialects import vector as _vec
            sent = _vec.BroadcastOp(v4, _raw(arith.constant(SENTINEL, type=T.i32))).result
        # my own slot <- sentinel
        llvm.StoreOp(sent, llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), _raw(lds_base + tid * 16)).result,
                     alignment=16)
        gpu.barrier()
        gbyte = (bid * threads + tid) * 16
        if const_expr(vgpr):
            loaded = rocdl.raw_ptr_buffer_load(v4, sr, _raw(fx.Int32(gbyte)), _raw(fx.Int32(0)), aux=0)
        else:
            wave_lds = rocdl.readfirstlane(T.i32, _raw(lds_base + wave * 1024))
            lptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), wave_lds).result
            if const_expr(asm_dma):
                # the same DMA as inline asm (as the delivered FlyDSL GEMMs issue it): the compiler cannot see it
                llvm.InlineAsmOp(None, [wave_lds, _raw(fx.Int32(gbyte)), sr],
                                 "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen lds", "s,v,s,~{memory}",
                                 has_side_effects=True)
            else:
              rocdl.raw_ptr_buffer_load_lds(sr, lptr, _raw(fx.Int32(16)), _raw(fx.Int32(gbyte)),
                                          _raw(fx.Int32(0)), _raw(fx.Int32(0)), aux=0)
        if const_expr(sync == "gpu_barrier"):
            gpu.barrier()
        elif const_expr(sync == "lgkm_bare"):
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()
        else:
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
            rocdl.s_barrier()
        nxt = (wave + 1) % waves
        rd = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), _raw(lds_base + nxt * 1024 + lane * 16)).result
        got = llvm.LoadOp(v4, rd, alignment=16).result
        if const_expr(vgpr):
            got = arith.addi(got, loaded)
        rocdl.raw_ptr_buffer_store(got, orr, _raw(fx.Int32(gbyte)), _raw(fx.Int32(0)),
                                   aux=ir.IntegerAttr.get(T.i32, 0))

    @flyc.jit
    def launch(OUT: fx.Pointer, SRC: fx.Pointer, stream: fx.Stream):
        race(OUT, SRC).launch(grid=(blocks,), block=(threads,), stream=stream)

    ex = torch.empty(blocks * words, dtype=torch.int32, device="cuda")
    p = lambda t: from_c_void_p(fx.Int32, t.data_ptr(), assumed_align=16)
    compiled = flyc.compile(launch, p(ex), p(ex), fx.Stream(torch.cuda.current_stream()))

    def call(out, src):
        compiled(p(out), p(src), fx.Stream(torch.cuda.current_stream()))

    return call


def expected(src, waves, blocks, vgpr=False):
    """What `out` must hold: each thread's word is the next wave's same-lane slot of its block."""
    s = src.view(blocks, waves, 64, 4)
    if vgpr:
        return (s.to(torch.int64) + SENTINEL).to(torch.int32).reshape(-1)  # int32 wrap, as the kernel's add
    return torch.roll(s, shifts=-1, dims=1).reshape(-1)
