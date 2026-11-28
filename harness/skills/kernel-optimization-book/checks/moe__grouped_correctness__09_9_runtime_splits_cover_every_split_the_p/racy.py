"""A split-K GEMM (fp32 out) with the racy hand-off the book warns of: the designated split (the LAST split, which
the split-major grid dispatches last) stores its partial with a plain store and raises a per-tile flag; every other
split adds its partial with an atomic add after polling that flag, but gives up after CAP polls (a capped wait) and
adds anyway. When every workgroup is resident at once the designated split is running and the hand-off works; when
the grid exceeds one dispatch round, early splits may give up before it starts, and its plain store then erases
their sums. `safe=True` is the correct arm (every split atomically adds into a zeroed C)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(a, b, c, flags, epoch, M, N, K, n_tiles_n, n_tiles, k_per_split, S: tl.constexpr, CAP: tl.constexpr,
            SAFE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    split = pid // n_tiles
    tile = pid % n_tiles
    tm = tile // n_tiles_n
    tn = tile % n_tiles_n
    rm = tm * BM + tl.arange(0, BM)
    rn = tn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    k0 = split * k_per_split
    for kk in range(0, k_per_split, BK):
        rk = k0 + kk + tl.arange(0, BK)
        x = tl.load(a + rm[:, None] * K + rk[None, :], mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        y = tl.load(b + rk[:, None] * N + rn[None, :], mask=(rk[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc += tl.dot(x, y)
    ptr = c + rm[:, None] * N + rn[None, :]
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    if SAFE:
        tl.atomic_add(ptr, acc, mask=mask, sem="relaxed")
    else:
        if split == S - 1:
            tl.store(ptr, acc, mask=mask)
            tl.debug_barrier()
            tl.atomic_xchg(flags + tile, epoch, sem="release")
        else:
            i = 0
            while (tl.atomic_add(flags + tile, 0, sem="acquire") != epoch) & (i < CAP):
                i += 1
            tl.atomic_add(ptr, acc, mask=mask, sem="relaxed")


class Gemm:
    def __init__(self, M, N, K, S, BM=64, BN=64, BK=64, cap=20000):
        self.M, self.N, self.K, self.S, self.BM, self.BN, self.BK, self.cap = M, N, K, S, BM, BN, BK, cap
        self.tn = triton.cdiv(N, BN)
        self.tiles = triton.cdiv(M, BM) * self.tn
        self.kps = triton.cdiv(triton.cdiv(K, S), BK) * BK
        self.flags = torch.zeros(self.tiles, dtype=torch.int32, device="cuda")
        self.epoch = 0

    @property
    def grid(self):
        return self.tiles * self.S

    def __call__(self, a, b, safe=False):
        self.epoch += 1
        c = torch.zeros(self.M, self.N, dtype=torch.float32, device="cuda")
        _kernel[(self.grid,)](a, b, c, self.flags, self.epoch, self.M, self.N, self.K, self.tn, self.tiles,
                              self.kps, S=self.S, CAP=self.cap, SAFE=safe, BM=self.BM, BN=self.BN, BK=self.BK,
                              num_warps=4)
        return c
