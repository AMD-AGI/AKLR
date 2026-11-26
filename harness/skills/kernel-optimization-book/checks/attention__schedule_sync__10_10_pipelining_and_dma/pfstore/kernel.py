"""Probe for attention/schedule_sync.md line 209 ("One in-order vmcnt for loads and stores: issue a prefetch before
heavy partial stores, never after"): a minimal FlyDSL tile loop. Every workgroup walks T tiles; per tile each lane
consumes L 16-byte words loaded the step before, runs a dependent FMA chain (A), writes S 16-byte partials, runs
a second dependent chain (C), and loops. The next tile's L loads are issued either just before the S stores
("before") or just after them ("after"); everything else is the same instruction stream, pinned by
sched_barrier. At the next tile's first use the compiler waits vmcnt(S) in the first order and vmcnt(0) in the
second: the in-order counter makes the load's wait include the stores.

LLVM's waitcnt pass merges the loop entry with the back edge and keeps the smaller count: with nothing but the
first tile's loads in flight at entry, it waits vmcnt(L-1..0) at the top of the loop in both orders, which drains
the stores in the "before" order too. matched=True gives the prologue the same burst of S stores, in the same
place relative to the loads, so the compiler's waits follow the order (vmcnt(S+L-1..S) before, vmcnt(L-1..0)
after)."""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Float32, Int32, T
from flydsl.expr.typing import Vector as Vec

THREADS = 256


@functools.cache
def build(before, grid, tiles, loads, stores, chain_a, chain_c, matched=False):
    words_tile = loads * THREADS * 4  # int32 words of one workgroup's tile

    @flyc.kernel
    def probe(x_t, y_t):
        tid = fx.thread_idx.x
        b = fx.Int32(fx.block_idx.x)
        xp = fx.get_iter(x_t)
        yp = fx.get_iter(y_t)
        base = b * (tiles * words_tile) + tid * 4

        def ld(t):
            return [fx.ptr_load(fx.add_offset(xp, base + t * words_tile + l * (THREADS * 4)), T.i32x4)
                    for l in range(loads)]

        def chain(v, n):
            for _ in range_constexpr(n):
                v = Vec(fx.fma(v, Vec.filled(4, 0.999, Float32), Vec.filled(4, 0.001, Float32)))
            return v

        def zero_stores():
            # the prologue's own burst of S stores (tile 0's partial slots, overwritten in step 0), so that the
            # loop entry has the same loads and stores in flight, in the same order, as the back edge
            obase0 = b * tiles * (stores * THREADS * 4) + tid * 4
            for s in range_constexpr(stores):
                fx.ptr_store(Vec.filled(4, 0, Int32), fx.add_offset(yp, obase0 + s * (THREADS * 4)))
            rocdl.sched_barrier(0)

        if const_expr(matched and not before):
            zero_stores()
        first = ld(fx.Int32(0))
        rocdl.sched_barrier(0)
        if const_expr(matched and before):
            zero_stores()
        init = [Vec.filled(4, 0.0, Float32)] + first
        for it, st in range(fx.Int32(0), fx.Int32(tiles), fx.Int32(1), init=init):
            acc = Vec(st[0])
            w = [st[1 + l] for l in range(loads)]
            itv = fx.Int32(it)
            nxt = (itv + fx.Int32(1) < fx.Int32(tiles)).select(itv + fx.Int32(1), itv)
            for l in range_constexpr(loads):
                acc = Vec(acc + Vec(w[l]).bitcast(Float32))
            acc = chain(acc, chain_a)
            rocdl.sched_barrier(0)
            if const_expr(before):
                nw = ld(nxt)
                rocdl.sched_barrier(0)
            obase = (b * tiles + itv) * (stores * THREADS * 4) + tid * 4
            for s in range_constexpr(stores):
                part = Vec(acc * Vec.filled(4, float(s + 1), Float32))
                fx.ptr_store(part.bitcast(Int32), fx.add_offset(yp, obase + s * (THREADS * 4)))
            rocdl.sched_barrier(0)
            if const_expr(not before):
                nw = ld(nxt)
                rocdl.sched_barrier(0)
            acc = chain(acc, chain_c)
            rocdl.sched_barrier(0)
            res = yield [acc] + nw

    @flyc.jit
    def launch(x_t, y_t, stream: fx.Stream):
        probe(x_t, y_t).launch(grid=(grid, 1, 1), block=(THREADS, 1, 1), stream=stream)

    def call(x, y):
        launch(x.view(-1), y.view(-1), fx.Stream(torch.cuda.current_stream()))

    return call


def buffers(grid, tiles, loads, stores, device="cuda"):
    x = torch.rand(grid * tiles * loads * THREADS * 4, dtype=torch.float32, device=device)
    y = torch.empty(grid * tiles * stores * THREADS * 4, dtype=torch.float32, device=device)
    return x, y
