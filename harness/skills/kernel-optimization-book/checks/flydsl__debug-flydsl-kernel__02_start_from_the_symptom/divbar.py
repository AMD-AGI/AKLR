"""Divergent-barrier probe (FlyDSL). `divbar.py <arm> <launches> [threads]`: one process launches one arm on 1024
workgroups x threads (default 256)
and prints JSON: {"arm", "launches", "completed", "launches_with_stale", "stale_reads"}.

Each thread, for two rounds r: writes LDS[r*T+tid] = bid*3*T + r*T + tid (T threads), passes the arm's barrier
structure, reads the slot of thread (tid+64) % T (a thread of the next wave) and counts a mismatch as a stale read.
Arms (wave = tid // 64, lane = tid % 64):
  none               no barrier at all (shows the detector sees a race)
  uniform            one barrier, all threads (control)
  lane_skip          barrier only where lane < 32 (half the lanes of every wave diverge)
  lane1_skip         barrier only where lane == 0 (63 of 64 lanes of every wave skip it)
  lane_extra         barrier for all, plus one more where lane < 32 (every wave runs two)
  wave_extra         barrier for all, plus one more where wave == 0 (one whole wave runs an extra barrier)
  wave_skip          barrier only where wave < waves/2 (the upper half of the waves skip the only barrier)
  wave_loop          barrier in a runtime loop of wave + 1 trips (each wave runs a different count)
  wave_arms          if wave < waves/2: write/barrier else: write scratch/write/barrier (wave-uniform arms, one barrier each;
                     the scratch store keeps the compiler from merging the arms)
"""
import json
import sys

import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import arith, gpu, range_constexpr, const_expr
from flydsl.expr.arith import ArithValue
from flydsl.expr.typing import T, Int32
from flydsl.utils.smem_allocator import SmemAllocator, SmemPtr
from flydsl.runtime.device import get_rocm_arch
from flydsl._mlir import ir
from flydsl.expr.typing import full
from flydsl.expr.numeric import Float32

ARMS = ("none", "uniform", "lane_skip", "lane1_skip", "lane_extra", "wave_extra", "wave_skip", "wave_arms", "wave_loop")
BLOCKS, THREADS, ROUNDS = 1024, 256, 2


def build(arm):
    allocator = SmemAllocator(None, arch=get_rocm_arch())
    off = allocator._align(allocator.ptr, 16)
    allocator.ptr = off + (ROUNDS + 1) * THREADS * 4

    @flyc.kernel
    def probe(Out: fx.Tensor):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = tid // 64
        lds = SmemPtr(allocator.get_base(), off, T.f32, shape=((ROUNDS + 1) * THREADS,))
        lds.get()
        nb = (tid + 64) % THREADS
        wrong = arith.constant(0.0, type=T.f32)
        one = arith.constant(1.0, type=T.f32)
        zero = arith.constant(0.0, type=T.f32)
        for r in range_constexpr(ROUNDS):
            mine = ArithValue(bid * (ROUNDS + 1) * THREADS + r * THREADS + tid).index_cast(T.index)
            v = arith.sitofp(T.f32, ArithValue(bid * (ROUNDS + 1) * THREADS + r * THREADS + tid))
            want = arith.sitofp(T.f32, ArithValue(bid * (ROUNDS + 1) * THREADS + r * THREADS + nb))
            widx = ArithValue(tid + r * THREADS).index_cast(T.index)
            ridx = ArithValue(nb + r * THREADS).index_cast(T.index)
            if const_expr(arm == "wave_arms"):
                if wave < Int32(THREADS // 128):
                    SmemPtr.store(lds, v, [widx])
                    gpu.barrier()
                else:
                    SmemPtr.store(lds, v, [ArithValue(tid + ROUNDS * THREADS).index_cast(T.index)])  # scratch: arms differ
                    SmemPtr.store(lds, v, [widx])
                    gpu.barrier()
            else:
                SmemPtr.store(lds, v, [widx])
                if const_expr(arm == "uniform"):
                    gpu.barrier()
                if const_expr(arm == "lane_skip"):
                    if lane < Int32(32):
                        gpu.barrier()
                if const_expr(arm == "lane1_skip"):
                    if lane == Int32(0):
                        gpu.barrier()
                if const_expr(arm == "lane_extra"):
                    gpu.barrier()
                    if lane < Int32(32):
                        gpu.barrier()
                if const_expr(arm == "wave_extra"):
                    gpu.barrier()
                    if wave == Int32(0):
                        gpu.barrier()
                if const_expr(arm == "wave_loop"):
                    for _i in range(Int32(0), wave + 1, Int32(1)):
                        gpu.barrier()
                if const_expr(arm == "wave_skip"):
                    if wave < Int32(THREADS // 128):
                        gpu.barrier()
            got = SmemPtr.load(lds, [ridx])
            bad = arith.cmpf(arith.CmpFPredicate.UNE, got, want)
            wrong = ArithValue(wrong) + ArithValue(bad).select(one, zero)
        out = fx.rocdl.make_buffer_tensor(Out)
        div = fx.logical_divide(out, fx.make_layout(1, 1))
        atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), 32)
        reg_ty = fx.MemRefType.get(T.f32, fx.LayoutType.get(1, 1), fx.AddressSpace.Register)
        rr = fx.memref_alloca(reg_ty, fx.make_layout(1, 1))
        fx.memref_store_vec(full(1, Float32(wrong), Float32), rr)
        fx.copy_atom_call(atom, rr, fx.slice(div, (None, bid * THREADS + tid)))

    @flyc.jit
    def launch(Out: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        allocator.finalized = False
        ctx = CompilationContext.get_current()
        with ir.InsertionPoint(ctx.gpu_module_body):
            allocator.finalize()
        probe(Out).launch(grid=(BLOCKS, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


def main(arm, launches):
    if len(sys.argv) > 3:
        global THREADS
        THREADS = int(sys.argv[3])
    out = torch.full((BLOCKS * THREADS,), -1.0, device="cuda")
    fn = build(arm)
    stale_launches = stale = completed = 0
    for _ in range(launches):
        out.fill_(-1.0)
        fn(out, torch.cuda.current_stream())
        torch.cuda.synchronize()
        completed += 1
        unwritten = int((out < 0).sum())
        assert unwritten == 0, f"{unwritten} threads wrote nothing"
        s = int(out.sum())
        stale += s
        stale_launches += s > 0
    print(json.dumps({"arm": arm, "launches": launches, "completed": completed,
                      "launches_with_stale": stale_launches, "stale_reads": stale}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
