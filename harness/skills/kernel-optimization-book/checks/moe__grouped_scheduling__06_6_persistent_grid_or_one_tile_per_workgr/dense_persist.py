"""A dense bf16 GEMM C = A @ B^T (A m x K, B N x K) in Triton, one tile body, with the grid's structure as the knob:

    mode 0   one tile per workgroup: grid = tiles, plain K loop
    mode 1   persistent grid-stride, nested loops: grid P, worker w runs tiles w, w + P, ...; each tile's K loop
             is pipelined on its own, so the next tile's fill starts after this tile's epilogue
    mode 2   persistent grid-stride, one flattened loop over (tile, K block) with the epilogue on the tile's last
             K block: the software pipeliner issues the next tile's first loads before this tile's store
             (the "next tile's fill overlapping this tile's epilogue" form)

Tile t -> (t // TN, t % TN), n fastest, so consecutive tiles share an A row panel; every mode walks the same order.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _gemm(A, B, C, M, N, K, T, TN,
          MODE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr):
    pid = tl.program_id(0)
    rk = tl.arange(0, BK)
    if MODE == 0:
        tm = pid // TN
        tn = pid % TN
        rm = tm * BM + tl.arange(0, BM)
        rn = tn * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, K, BK):
            a = tl.load(A + rm[:, None] * K + (k + rk)[None, :], mask=(rm < M)[:, None], other=0.0)
            b = tl.load(B + rn[:, None] * K + (k + rk)[None, :])
            acc += tl.dot(a, tl.trans(b))
        tl.store(C + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=(rm < M)[:, None])
    elif MODE == 1:
        for tile in range(pid, T, tl.num_programs(0)):
            tm = tile // TN
            tn = tile % TN
            rm = tm * BM + tl.arange(0, BM)
            rn = tn * BN + tl.arange(0, BN)
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for k in range(0, K, BK):
                a = tl.load(A + rm[:, None] * K + (k + rk)[None, :], mask=(rm < M)[:, None], other=0.0)
                b = tl.load(B + rn[:, None] * K + (k + rk)[None, :])
                acc += tl.dot(a, tl.trans(b))
            tl.store(C + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=(rm < M)[:, None])
    else:
        P = tl.num_programs(0)
        kt = K // BK
        my_tiles = (T - pid + P - 1) // P
        tile = pid
        ki = -1
        rm = tl.arange(0, BM)
        rn = tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for it in tl.range(0, kt * my_tiles, num_stages=STAGES):
            ki = tl.where(ki == kt - 1, 0, ki + 1)
            if ki == 0:
                tile = tl.where(it == 0, pid, tile + P)
                rm = (tile // TN) * BM + tl.arange(0, BM)
                rn = (tile % TN) * BN + tl.arange(0, BN)
            a = tl.load(A + rm[:, None] * K + (ki * BK + rk)[None, :], mask=(rm < M)[:, None], other=0.0)
            b = tl.load(B + rn[:, None] * K + (ki * BK + rk)[None, :])
            acc += tl.dot(a, tl.trans(b))
            if ki == kt - 1:
                tl.store(C + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=(rm < M)[:, None])
                acc = tl.zeros((BM, BN), dtype=tl.float32)


COMPILED = {}


def launch(a, b, c, mode, grid=256, BM=256, BN=256, BK=64, stages=2, warps=8):
    M, K = a.shape
    N = b.shape[0]
    assert N % BN == 0 and K % BK == 0
    TN = N // BN
    T = triton.cdiv(M, BM) * TN
    g = T if mode == 0 else min(grid, T)
    k = _gemm[(g,)](a, b, c, M, N, K, T, TN, MODE=mode, BM=BM, BN=BN, BK=BK, STAGES=stages,
                    num_warps=warps, num_stages=stages)
    COMPILED[(mode, BM, BN)] = k
    return c


def regs(mode, BM=256, BN=256):
    k = COMPILED.get((mode, BM, BN))
    return (getattr(k, "n_regs", None), getattr(k, "n_spills", None)) if k is not None else (None, None)
