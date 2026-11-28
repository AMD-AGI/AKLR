"""A minimal Triton grouped GEMM (out[rows of g] = A[rows of g] @ W[g]^T) on a static upper-bound grid of
(ceil(M_total/BM) + G) * n_blocks workgroups, two ways for the dead ones to leave:
  exit=True : `if m_tile >= live: return` before any load (live read from the device)
  exit=False: zero-row tile (rows = 0, every load masked off, stores dropped), runs the full K loop."""
import torch
import triton
import triton.language as tl


@triton.jit
def _grouped(a_ptr, w_ptr, o_ptr, tile_group, tile_start, tile_rows, live_ptr, N, K,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, EXIT: tl.constexpr):
    pid = tl.program_id(0)
    nb = tl.cdiv(N, BN)
    mt = pid // nb
    nt = pid % nb
    if EXIT:
        live = tl.load(live_ptr)
        if mt >= live:
            return
    g = tl.load(tile_group + mt)
    start = tl.load(tile_start + mt)
    rows = tl.load(tile_rows + mt)
    offs_m = tl.arange(0, BM)
    offs_n = nt * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mmask = offs_m < rows
    a = a_ptr + (start + offs_m)[:, None].to(tl.int64) * K + offs_k[None, :]
    w = w_ptr + g.to(tl.int64) * N * K + offs_n[:, None].to(tl.int64) * K + offs_k[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        x = tl.load(a, mask=mmask[:, None], other=0.0)
        y = tl.load(w, mask=(offs_n[:, None] < N) & (rows > 0), other=0.0)
        acc += tl.dot(x, tl.trans(y))
        a += BK
        w += BK
    o = o_ptr + (start + offs_m)[:, None].to(tl.int64) * N + offs_n[None, :]
    tl.store(o, acc.to(tl.bfloat16), mask=mmask[:, None] & (offs_n[None, :] < N))


def tables(sizes, BM, device="cuda"):
    """Tile table of the upper-bound grid: live tiles first, then dead ones (rows 0). Returns tensors, live, bound."""
    M_total, G = sum(sizes), len(sizes)
    bound = -(-M_total // BM) + G
    grp, st, rw = [], [], []
    off = 0
    for g, m in enumerate(sizes):
        for s in range(0, m, BM):
            grp.append(g); st.append(off + s); rw.append(min(BM, m - s))
        off += m
    live = len(grp)
    while len(grp) < bound:
        grp.append(0); st.append(0); rw.append(0)
    t = lambda v: torch.tensor(v, dtype=torch.int32, device=device)
    return t(grp), t(st), t(rw), t([live]), live, bound


def make(sizes, N, K, BM=256, BN=128, BK=64, warps=8, stages=2, seed=0):
    torch.manual_seed(seed)
    G, M_total = len(sizes), sum(sizes)
    A = torch.randn(M_total, K, dtype=torch.bfloat16, device="cuda")
    W = torch.randn(G, N, K, dtype=torch.bfloat16, device="cuda") / K ** 0.5
    grp, st, rw, live_t, live, bound = tables(sizes, BM)
    nb = -(-N // BN)
    outs = {}

    def arm(exit_):
        out = torch.empty(M_total, N, dtype=torch.bfloat16, device="cuda")
        outs[exit_] = out
        def call():
            _grouped[(bound * nb,)](A, W, out, grp, st, rw, live_t, N, K, BM=BM, BN=BN, BK=BK, EXIT=exit_,
                                    num_warps=warps, num_stages=stages)
        return call

    def reference():
        ref = torch.empty(M_total, N, dtype=torch.bfloat16, device="cuda")
        off = 0
        for g, m in enumerate(sizes):
            ref[off:off + m] = A[off:off + m] @ W[g].t()
            off += m
        return ref

    return arm(True), arm(False), outs, reference, live, bound, nb
