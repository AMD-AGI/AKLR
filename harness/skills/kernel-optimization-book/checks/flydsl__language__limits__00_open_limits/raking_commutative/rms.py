"""FlyDSL RMSNorm of bf16 rows, one row per block of BLOCK threads, the row's sum of squares folded by one of five
block reductions. Only the cross-warp fold differs between the variants (the probe of limits.md line 44)."""

import functools

import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.struct import Struct

WARP = 64
F = fx.Float32
ALGOS = {
    "warp_reductions": fx.coop.BlockReduceAlgorithm.WARP_REDUCTIONS,
    "raking": fx.coop.BlockReduceAlgorithm.RAKING,
    "raking_commutative": fx.coop.BlockReduceAlgorithm.RAKING_COMMUTATIVE_ONLY,
}


@functools.lru_cache(maxsize=None)
def build(algo: str, h: int, BLOCK: int):
    NW = BLOCK // WARP
    per = h // BLOCK
    assert per * BLOCK == h
    if algo in ("one_warp_fold", "slot_warp_reduce"):
        Storage = Struct["slots": fx.Array[F, NW], "result": fx.Array[F, 1]]
    else:
        P = fx.coop.BlockReduce[F, BLOCK, ALGOS[algo]]
        Storage = P.SharedStorage

    @flyc.kernel(known_block_size=[BLOCK, 1, 1])
    def rms_kernel(x: fx.Tensor, w: fx.Tensor, o: fx.Tensor, eps: fx.Float32):
        tid = gpu.thread_id("x")
        row = gpu.block_id("x")
        base = row * h + tid
        xs = [F(x[base + j * BLOCK]) for j in range_constexpr(per)]
        sq = xs[0] * xs[0]
        for j in range_constexpr(1, per):
            sq = sq + xs[j] * xs[j]
        storage = fx.SharedAllocator().allocate(Storage).peek()
        if const_expr(algo == "one_warp_fold"):
            # each warp's total in a slot; warp 0 alone folds the NW slots with a NW-wide warp reduce
            lane = tid % WARP
            wid = tid // WARP
            part = fx.coop.warp_reduce(sq, fx.ReductionOp.ADD)
            if lane == 0:
                storage.slots[wid] = part
            fx.barrier()
            if wid == 0:
                v = F(storage.slots[lane % NW])
                tot = fx.coop.warp_reduce(v, fx.ReductionOp.ADD, width=NW)
                if lane == 0:
                    storage.result[0] = tot
            fx.barrier()
            total = F(storage.result[0])
        elif const_expr(algo == "slot_warp_reduce"):
            # each warp's total in a slot; every warp reads the NW slots one per lane and folds them with an
            # NW-wide warp reduce: log2(NW) shuffle steps instead of NW-1 dependent combines, no second barrier
            lane = tid % WARP
            wid = tid // WARP
            part = fx.coop.warp_reduce(sq, fx.ReductionOp.ADD)
            if lane == 0:
                storage.slots[wid] = part
            fx.barrier()
            total = fx.coop.warp_reduce(F(storage.slots[lane % NW]), fx.ReductionOp.ADD, width=NW)
        else:
            total = P(sq, fx.ReductionOp.ADD, storage=storage)
        rstd = fx.rsqrt(total / F(h) + eps)
        for j in range_constexpr(per):
            o[base + j * BLOCK] = fx.BFloat16((xs[j] * rstd) * F(w[tid + j * BLOCK]))

    @flyc.jit
    def launch(x: fx.Tensor, w: fx.Tensor, o: fx.Tensor, eps: fx.Float32, m: fx.Int32,
               stream: fx.Stream = fx.Stream(None)):
        rms_kernel(x, w, o, eps).launch(grid=(m, 1, 1), block=(BLOCK, 1, 1), stream=stream)

    return launch


def run_with(algo, block, *, x, weight, epsilon, normalized):
    m, h = x.shape
    build(algo, h, block)(x.view(-1), weight, normalized.view(-1), float(epsilon), m,
                   stream=torch.cuda.current_stream())
