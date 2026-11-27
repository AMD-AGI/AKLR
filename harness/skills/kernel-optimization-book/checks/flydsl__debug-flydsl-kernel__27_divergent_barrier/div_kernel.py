"""Probe kernel for flydsl/debug-flydsl-kernel.md line 395 (E2): a gpu.barrier() under a runtime `if`.

One workgroup of WAVES waves. Each thread loads its word V from `src` (global), stores it to its own LDS slot,
reaches the barrier(s) of ARM, then reads the slot of the same lane in the NEXT wave and stores it to `out`.
A word of `out` that is not the next wave's V is a stale LDS read. ARM:
  hoisted          one unconditional gpu.barrier()
  lane_skip        the only barrier under `if lane < SPLIT` (lanes of every wave diverge)
  lane_extra       unconditional barrier, plus an extra one under `if lane < SPLIT` before the LDS store
  wave_extra       unconditional barrier, plus an extra one under `if wave == 0` before the LDS store
  wave_skip        the only barrier under `if wave != 0` (wave 0 skips it)
  wave_skip_half   the only barrier under `if wave >= WAVES/2` (the lower half of the waves skips it)
  wave_uniform     `if wave < WAVES/2: store V; barrier  else: store V^0 (other code); barrier` - one each
                   (the compiler merges the two barriers into one after the join: see isa_probe.py)
  wave_uniform_kept  as wave_uniform, but each arm also reads and stores after its barrier and the else arm has an
                   `s_nop 0` (inline asm) there, so the two s_barrier stay in their arms
  wave_uniform_mismatch  as wave_uniform_kept, but the `if` arm runs two barriers (store; barrier; s_nop; barrier)
  wave_extra_tail  hoisted, plus an extra barrier under `if wave == 0` after its last store (others have ended)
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

ARMS = ("hoisted", "lane_skip", "lane_extra", "wave_extra", "wave_skip", "wave_skip_half", "wave_uniform",
        "wave_uniform_kept", "wave_uniform_mismatch", "wave_extra_tail")


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _resource(ptr, nbytes):
    addr = fx.Int64(fx.ptrtoint(ptr))
    base = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr"), _raw(addr)).result
    return rocdl.MakeBufferRsrcOp(
        ir.Type.parse("!llvm.ptr<8>"), base, _raw(arith.constant(0, type=T.i16)),
        _raw(arith.constant(nbytes, type=T.i64)), _raw(arith.constant((7 << 12) | (4 << 15), type=T.i32))).result


@functools.cache
def build(arm, waves, blocks, split=32):
    threads = waves * 64
    nbytes = blocks * threads * 4
    half = waves // 2

    @fx.struct
    class Storage:
        buf: fx.Array[fx.Int32, threads, 16]

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def div(OUT: fx.Pointer, SRC: fx.Pointer):
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = tid // 64
        bid = fx.block_idx.x
        shared = fx.SharedAllocator().allocate(Storage).peek()
        lds_base = fx.Int32(fx.ptrtoint(shared.buf.ptr))
        sr = _resource(SRC, nbytes)
        orr = _resource(OUT, nbytes)
        gbyte = (bid * threads + tid) * 4
        v = rocdl.raw_ptr_buffer_load(T.i32, sr, _raw(fx.Int32(gbyte)), _raw(fx.Int32(0)), aux=0)
        mine = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), _raw(lds_base + tid * 4)).result
        if const_expr(arm == "lane_extra"):
            if lane < split:
                gpu.barrier()
        if const_expr(arm == "wave_extra"):
            if wave == 0:
                gpu.barrier()
        if const_expr(arm not in ("wave_uniform", "wave_uniform_kept", "wave_uniform_mismatch")):
            llvm.StoreOp(v, mine, alignment=4)
        if const_expr(arm in ("hoisted", "lane_extra", "wave_extra", "wave_extra_tail")):
            gpu.barrier()
        elif const_expr(arm == "lane_skip"):
            if lane < split:
                gpu.barrier()
        elif const_expr(arm == "wave_skip"):
            if wave != 0:
                gpu.barrier()
        elif const_expr(arm == "wave_skip_half"):
            if wave >= half:
                gpu.barrier()
        elif const_expr(arm == "wave_uniform"):
            if wave < half:
                llvm.StoreOp(v, mine, alignment=4)
                gpu.barrier()
            else:
                w = arith.xori(arith.xori(v, _raw(arith.constant(0x5A5A, type=T.i32))),
                               _raw(arith.constant(0x5A5A, type=T.i32)))
                llvm.StoreOp(w, mine, alignment=4)
                gpu.barrier()
        nxt = (wave + 1) % waves
        rd = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), _raw(lds_base + (nxt * 64 + lane) * 4)).result
        if const_expr(arm in ("wave_uniform_kept", "wave_uniform_mismatch")):
            if wave < half:
                llvm.StoreOp(v, mine, alignment=4)
                gpu.barrier()
                if const_expr(arm == "wave_uniform_mismatch"):
                    llvm.InlineAsmOp(None, [], "s_nop 0", "", has_side_effects=True)
                    gpu.barrier()
                got = llvm.LoadOp(T.i32, rd, alignment=4).result
                rocdl.raw_ptr_buffer_store(got, orr, _raw(fx.Int32(gbyte)), _raw(fx.Int32(0)),
                                           aux=ir.IntegerAttr.get(T.i32, 0))
            else:
                llvm.StoreOp(v, mine, alignment=4)
                gpu.barrier()
                llvm.InlineAsmOp(None, [], "s_nop 0", "", has_side_effects=True)
                got = llvm.LoadOp(T.i32, rd, alignment=4).result
                rocdl.raw_ptr_buffer_store(got, orr, _raw(fx.Int32(gbyte)), _raw(fx.Int32(0)),
                                           aux=ir.IntegerAttr.get(T.i32, 0))
        else:
            got = llvm.LoadOp(T.i32, rd, alignment=4).result
            rocdl.raw_ptr_buffer_store(got, orr, _raw(fx.Int32(gbyte)), _raw(fx.Int32(0)),
                                       aux=ir.IntegerAttr.get(T.i32, 0))
        if const_expr(arm == "wave_extra_tail"):
            if wave == 0:
                gpu.barrier()

    @flyc.jit
    def launch(OUT: fx.Pointer, SRC: fx.Pointer, stream: fx.Stream):
        div(OUT, SRC).launch(grid=(blocks,), block=(threads,), stream=stream)

    ex = torch.empty(blocks * threads, dtype=torch.int32, device="cuda")
    p = lambda t: from_c_void_p(fx.Int32, t.data_ptr(), assumed_align=16)
    compiled = flyc.compile(launch, p(ex), p(ex), fx.Stream(torch.cuda.current_stream()))

    def call(out, src):
        compiled(p(out), p(src), fx.Stream(torch.cuda.current_stream()))

    return call


def expected(src, waves, blocks):
    return torch.roll(src.view(blocks, waves, 64), shifts=-1, dims=1).reshape(-1)
