"""The m <= 16 kernel of the delivered Triton GEMM gemm_n6144_k2048/8307d207feb8e734 (one 32-column N tile per
workgroup, all K in registers, bf16 store once), with test switches set on the module after loading:

CFG["grid"]   "floor": n // 32 workgroups (as delivered) | "ceil": ceil(n / 32)
CFG["store"]  "none": no N predicate (as delivered) | "elem": per-element n < N |
              "vec_start": per 8-element (16 B) vector, stored when its first column is < N |
              "vec_whole": per 8-element vector, stored only when wholly < N
CFG["probe"]  "none" | "dropA_live": a replaced by a constant, acc stored | "dropA_dead": the same, acc not stored
              (zeros stored instead, so the dot and every load feeding it are dead code)
"""

import functools

import torch
import triton
import triton.language as tl

CFG = {"grid": "floor", "store": "none", "probe": "none"}


@triton.jit
def _kernel(A, B, C, M, N: tl.constexpr, K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
            BLOCK_K: tl.constexpr, N_TILES: tl.constexpr, NXCD: tl.constexpr, REMAP: tl.constexpr,
            EVEN_M: tl.constexpr, STORE: tl.constexpr, PROBE: tl.constexpr):
    pid = tl.program_id(0)
    if REMAP:
        pid = (pid % NXCD) * (N_TILES // NXCD) + (pid // NXCD)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_k = tl.max_contiguous(tl.multiple_of(offs_k, BLOCK_K), BLOCK_K)
    offs_n = tl.multiple_of(offs_n, BLOCK_N)
    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_n[None, :] * K + offs_k[:, None]
    m_mask = offs_m < M
    n_in = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in tl.range(0, K // BLOCK_K):
        if PROBE == 0:
            if EVEN_M:
                a = tl.load(a_ptrs)
            else:
                a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        else:
            a = tl.full((BLOCK_M, BLOCK_K), 1.0, dtype=tl.bfloat16)
        if STORE == 0:
            b = tl.load(b_ptrs, cache_modifier=".cg")
        else:
            b = tl.load(b_ptrs, mask=n_in[None, :], other=0.0, cache_modifier=".cg")
        acc = tl.dot(a, b, acc=acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K
    if PROBE == 2:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    if STORE == 0:
        n_ok = offs_n >= 0
    elif STORE == 1:
        n_ok = n_in
    elif STORE == 2:
        n_ok = (offs_n // 8) * 8 < N
    else:
        n_ok = (offs_n // 8) * 8 + 8 <= N
    tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=m_mask[:, None] & n_ok[None, :])


_STORE = {"none": 0, "elem": 1, "vec_start": 2, "vec_whole": 3}
_PROBE = {"none": 0, "dropA_live": 1, "dropA_dead": 2}


@functools.cache
def _launch_for(a_shape, b_shape, grid_mode, store, probe):
    m, k = a_shape
    n = b_shape[0]
    tiles = n // 32 if grid_mode == "floor" else triton.cdiv(n, 32)
    block_k = 512 if m == 1 else 256

    def launch(a, b, out):
        _kernel[(tiles,)](a, b, out, m, N=n, K=k, BLOCK_M=16, BLOCK_N=32, BLOCK_K=block_k, N_TILES=tiles, NXCD=8,
                          REMAP=tiles % 8 == 0, EVEN_M=m == 16, STORE=_STORE[store], PROBE=_PROBE[probe],
                          num_warps=2, num_stages=3, waves_per_eu=2)

    return launch


def run(*, a, b, trans_b, bias, out_dtype, out):
    assert a.shape[0] <= 16
    _launch_for(tuple(a.shape), tuple(b.shape), CFG["grid"], CFG["store"], CFG["probe"])(a, b, out)
