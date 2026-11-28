"""Minimal Triton bf16 M-split grouped NT GEMM: C[rows of g] = A[rows of g] @ B[g]^T, B is [G, N, K].
One tile per workgroup; the only knob is the map from program id to logical tile (row-major over
(global m-tile, n-tile), groups in order). The hardware deals program ids round-robin over the 8 XCDs."""
import torch
import triton
import triton.language as tl

N_XCD = 8


@triton.jit
def _grouped_nt(a_ptr, b_ptr, c_ptr, tile_group, tile_row0, tile_rowend, T, N, K,
                MODE: tl.constexpr, BAND: tl.constexpr, PER_XCD: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    n_tiles_n = tl.cdiv(N, BN)
    if MODE == 0:      # hardware round-robin: logical tile = pid
        t = pid
    elif MODE == 1:    # contiguous eighth: XCD x takes logical tiles [x*PER_XCD, (x+1)*PER_XCD)
        t = (pid % 8) * PER_XCD + pid // 8
    else:              # bands of BAND consecutive tiles dealt to XCDs in turn
        local = pid // 8
        t = (local // BAND) * 8 * BAND + (pid % 8) * BAND + local % BAND
    if t >= T:
        return
    mt = t // n_tiles_n
    nt = t % n_tiles_n
    g = tl.load(tile_group + mt)
    r0 = tl.load(tile_row0 + mt)
    rend = tl.load(tile_rowend + mt)
    rm = r0 + tl.arange(0, BM)
    rn = nt * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mmask = rm < rend
    a_p = a_ptr + rm[:, None].to(tl.int64) * K + rk[None, :]
    b_p = b_ptr + g.to(tl.int64) * N * K + rn[:, None].to(tl.int64) * K + rk[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_p, mask=mmask[:, None], other=0.0)
        b = tl.load(b_p)
        acc += tl.dot(a, tl.trans(b))
        a_p += BK
        b_p += BK
    c_p = c_ptr + rm[:, None].to(tl.int64) * N + rn[None, :]
    tl.store(c_p, acc.to(tl.bfloat16), mask=mmask[:, None])


class Grouped:
    BM, BN, BK = 256, 256, 64

    def __init__(self, sizes, N, K, device="cuda"):
        self.sizes, self.N, self.K = list(sizes), N, K
        groups, row0, rowend = [], [], []
        start = 0
        for g, s in enumerate(self.sizes):
            for r in range(start, start + s, self.BM):
                groups.append(g); row0.append(r); rowend.append(start + s)
            start += s
        self.M = start
        self.tile_group = torch.tensor(groups, dtype=torch.int32, device=device)
        self.tile_row0 = torch.tensor(row0, dtype=torch.int32, device=device)
        self.tile_rowend = torch.tensor(rowend, dtype=torch.int32, device=device)
        self.T = len(groups) * triton.cdiv(N, self.BN)

    def __call__(self, a, b, c, mode=0, band=1):
        per_xcd = triton.cdiv(self.T, N_XCD)
        if mode == 2:
            grid = triton.cdiv(self.T, N_XCD * band) * N_XCD * band
        else:
            grid = per_xcd * N_XCD
        _grouped_nt[(grid,)](a, b, c, self.tile_group, self.tile_row0, self.tile_rowend, self.T, self.N, self.K,
                             MODE=mode, BAND=band, PER_XCD=per_xcd, BM=self.BM, BN=self.BN, BK=self.BK,
                             num_warps=8, num_stages=2)
        return c


def skew_sizes(M, G, ratio, align=16, descending=False):
    """Group sizes summing to M, log-uniform from 1 to ``ratio`` (largest:smallest), ascending unless asked."""
    if ratio <= 1:
        w = [1.0] * G
    else:
        w = [ratio ** (g / (G - 1)) for g in range(G)]
    tot = sum(w)
    s = [max(align, int(M * x / tot) // align * align) for x in w]
    s[-1] += M - sum(s)
    if descending:
        s = s[::-1]
    return s


def reference(a, b, sizes):
    out, start = [], 0
    for g, s in enumerate(sizes):
        out.append(a[start:start + s].float() @ b[g].float().T)
        start += s
    return torch.cat(out)
