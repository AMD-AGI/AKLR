"""A minimal Triton grouped GEMM (M split per group, NT: out[rows of g] = x[rows of g] @ w[g].T) whose arms differ only
in how a tile finds its group. Built for the check of moe/grouped_group_mapping.md §5 (no grouped GEMM with a
device-side lookup exists on this machine).

Lookup forms (``form``):
  vec   lane-resident table: the [G] per-group tile counts spread across the lanes of the program, an inclusive
        cumsum, owner = count of inclusive prefixes <= t (the ballot/popcount rule), entries read back by a
        masked reduction. Persistent: the table is built once per program, the count per tile.
  scan  per-tile O(G) scan: a serial loop over the G groups with scalar loads of the offsets, compare/select.
  table pre-built tile table: torch device ops before the launch (cumsum + searchsorted over the static M-tile
        bound), one (group, first row, rows) per M tile, three loads per tile (non-persistent only).
  carry monotone group carry (persistent only): live from one O(G) scan at entry, then each tile moves the
        carried group forward while t is past its end.
Grid: non-persistent = (ceil(M/BM) + G) * n_blocks with dead programs exiting; persistent = n_prog programs
walking t = pid, pid + n_prog, ... < live.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _body(x_ptr, w_ptr, o_ptr, g, m_start, m_end, local, nb, N, K,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = local // nb
    pid_n = local % nb
    rm = m_start + pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mmask = rm < m_end
    nmask = rn < N
    a_ptrs = x_ptr + rm.to(tl.int64)[:, None] * K + rk[None, :]
    b_ptrs = w_ptr + g.to(tl.int64) * N * K + rn.to(tl.int64)[None, :] * K + rk[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=mmask[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=nmask[None, :], other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK
    o_ptrs = o_ptr + rm.to(tl.int64)[:, None] * N + rn[None, :]
    tl.store(o_ptrs, acc.to(tl.bfloat16), mask=mmask[:, None] & nmask[None, :])


@triton.jit
def _vec_table(offs_ptr, nb, G: tl.constexpr, GP: tl.constexpr, BM: tl.constexpr):
    gi = tl.arange(0, GP)
    lo = tl.load(offs_ptr + gi, mask=gi < G, other=0)
    hi = tl.load(offs_ptr + gi + 1, mask=gi < G, other=0)
    cnt = (hi - lo + BM - 1) // BM * nb          # 0 past G
    incl = tl.cumsum(cnt, 0)
    return gi, incl, incl - cnt, lo, hi


@triton.jit
def _vec_pick(t, gi, incl, excl, lo, hi):
    g = tl.sum((incl <= t).to(tl.int32), 0)      # owner = lanes whose inclusive prefix <= t
    sel = gi == g
    ts = tl.sum(tl.where(sel, excl, 0), 0)
    m_start = tl.sum(tl.where(sel, lo, 0), 0)
    m_end = tl.sum(tl.where(sel, hi, 0), 0)
    return g, ts, m_start, m_end


@triton.jit
def _scan(offs_ptr, t, nb, G: tl.constexpr, BM: tl.constexpr):
    acc = tl.program_id(0) * 0
    gsel = acc
    ts = acc
    lo = tl.load(offs_ptr)
    for g in range(G):
        hi = tl.load(offs_ptr + g + 1)
        c = (hi - lo + BM - 1) // BM * nb
        hit = (t >= acc) & (t < acc + c)
        gsel = tl.where(hit, g, gsel)
        ts = tl.where(hit, acc, ts)
        acc += c
        lo = hi
    return gsel, ts, acc


@triton.jit
def k_vec(x_ptr, w_ptr, o_ptr, offs_ptr, nb, N, K, G: tl.constexpr, GP: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    t = tl.program_id(0)
    gi, incl, excl, lo, hi = _vec_table(offs_ptr, nb, G, GP, BM)
    live = tl.max(incl, 0)
    if t < live:
        g, ts, m_start, m_end = _vec_pick(t, gi, incl, excl, lo, hi)
        _body(x_ptr, w_ptr, o_ptr, g, m_start, m_end, t - ts, nb, N, K, BM, BN, BK)


@triton.jit
def k_scan(x_ptr, w_ptr, o_ptr, offs_ptr, nb, N, K, G: tl.constexpr, GP: tl.constexpr,
           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    t = tl.program_id(0)
    g, ts, live = _scan(offs_ptr, t, nb, G, BM)
    if t < live:
        m_start = tl.load(offs_ptr + g)
        m_end = tl.load(offs_ptr + g + 1)
        _body(x_ptr, w_ptr, o_ptr, g, m_start, m_end, t - ts, nb, N, K, BM, BN, BK)


@triton.jit
def k_table(x_ptr, w_ptr, o_ptr, tab_ptr, nb, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    t = tl.program_id(0)
    mt = t // nb
    g = tl.load(tab_ptr + 3 * mt)
    first = tl.load(tab_ptr + 3 * mt + 1)
    rows = tl.load(tab_ptr + 3 * mt + 2)
    if rows > 0:
        _body(x_ptr, w_ptr, o_ptr, g, first, first + rows, t % nb, nb, N, K, BM, BN, BK)


@triton.jit
def kp_vec(x_ptr, w_ptr, o_ptr, offs_ptr, nb, N, K, n_prog, G: tl.constexpr, GP: tl.constexpr,
           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    gi, incl, excl, lo, hi = _vec_table(offs_ptr, nb, G, GP, BM)
    live = tl.max(incl, 0)
    for t in range(tl.program_id(0), live, n_prog):
        g, ts, m_start, m_end = _vec_pick(t, gi, incl, excl, lo, hi)
        _body(x_ptr, w_ptr, o_ptr, g, m_start, m_end, t - ts, nb, N, K, BM, BN, BK)


@triton.jit
def kp_scan(x_ptr, w_ptr, o_ptr, offs_ptr, nb, N, K, n_prog, G: tl.constexpr, GP: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    _g, _ts, live = _scan(offs_ptr, pid, nb, G, BM)
    for t in range(pid, live, n_prog):
        g, ts, _l = _scan(offs_ptr, t, nb, G, BM)       # per-tile O(G) reload of the offsets
        m_start = tl.load(offs_ptr + g)
        m_end = tl.load(offs_ptr + g + 1)
        _body(x_ptr, w_ptr, o_ptr, g, m_start, m_end, t - ts, nb, N, K, BM, BN, BK)


@triton.jit
def kp_carry(x_ptr, w_ptr, o_ptr, offs_ptr, nb, N, K, n_prog, G: tl.constexpr, GP: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    _g, _ts, live = _scan(offs_ptr, pid, nb, G, BM)
    g = pid * 0
    start = g
    m_start = tl.load(offs_ptr)
    m_end = tl.load(offs_ptr + 1)
    c = (m_end - m_start + BM - 1) // BM * nb
    for t in range(pid, live, n_prog):
        while t >= start + c:                          # only forward: read the table on a group crossing
            start += c
            g += 1
            m_start = m_end
            m_end = tl.load(offs_ptr + g + 1)
            c = (m_end - m_start + BM - 1) // BM * nb
        _body(x_ptr, w_ptr, o_ptr, g, m_start, m_end, t - start, nb, N, K, BM, BN, BK)


class Grouped:
    """One problem: x [M, K], w [G, N, K], group offsets [G+1] int32 on the device. ``arm(form, persistent)`` is a
    function of no arguments making one call into its own output."""

    def __init__(self, lens, N, K, BM=128, BN=128, BK=64, num_warps=8, n_prog=256, seed=0):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.G, self.N, self.K = len(lens), N, K
        self.M = int(sum(lens))
        self.BM, self.BN, self.BK, self.num_warps, self.n_prog = BM, BN, BK, num_warps, n_prog
        assert K % BK == 0
        self.x = (torch.randn(self.M, K, generator=gen) * 0.5).to(torch.bfloat16).cuda()
        self.w = (torch.randn(self.G, N, K, generator=gen) * 0.05).to(torch.bfloat16).cuda()
        offs = [0]
        for n in lens:
            offs.append(offs[-1] + int(n))
        self.offs = torch.tensor(offs, dtype=torch.int32, device="cuda")
        self.nb = triton.cdiv(N, BN)
        self.mb = triton.cdiv(self.M, BM) + self.G               # static M-tile bound
        self.grid_np = self.mb * self.nb
        self.GP = max(16, triton.next_power_of_2(self.G))
        self.mtiles = torch.arange(self.mb, dtype=torch.int64, device="cuda")
        self.outs = {}

    def reference(self):
        out = torch.empty(self.M, self.N, dtype=torch.bfloat16, device="cuda")
        o = self.offs.tolist()
        for g in range(self.G):
            if o[g + 1] > o[g]:
                out[o[g]:o[g + 1]] = (self.x[o[g]:o[g + 1]].float() @ self.w[g].float().T).to(torch.bfloat16)
        return out

    def _table(self):
        lens = (self.offs[1:] - self.offs[:-1]).to(torch.int64)
        mt = (lens + self.BM - 1) // self.BM
        cum = torch.cumsum(mt, 0)
        g = torch.searchsorted(cum, self.mtiles, right=True)
        gc = g.clamp(max=self.G - 1)
        offs64 = self.offs.to(torch.int64)
        first = offs64[gc] + (self.mtiles - (cum[gc] - mt[gc])) * self.BM
        rows = (offs64[gc + 1] - first).clamp(min=0, max=self.BM)
        rows = torch.where(g < self.G, rows, torch.zeros_like(rows))
        return torch.stack((gc, first, rows), 1).to(torch.int32).contiguous()

    def arm(self, form, persistent):
        key = (form, persistent)
        out = self.outs.setdefault(key, torch.empty(self.M, self.N, dtype=torch.bfloat16, device="cuda"))
        cfg = dict(BM=self.BM, BN=self.BN, BK=self.BK, num_warps=self.num_warps)
        a = (self.x, self.w, out)
        if form == "table":
            assert not persistent
            def call():
                k_table[(self.grid_np,)](*a, self._table(), self.nb, self.N, self.K, **cfg)
        elif persistent:
            kern = {"vec": kp_vec, "scan": kp_scan, "carry": kp_carry}[form]
            def call():
                kern[(self.n_prog,)](*a, self.offs, self.nb, self.N, self.K, self.n_prog, G=self.G, GP=self.GP, **cfg)
        else:
            kern = {"vec": k_vec, "scan": k_scan}[form]
            def call():
                kern[(self.grid_np,)](*a, self.offs, self.nb, self.N, self.K, G=self.G, GP=self.GP, **cfg)
        return call, out


def lengths(G, M, load, seed=0):
    """Group lengths summing to M. balanced: equal (not BLOCK_M-aligned in general); skewed: Zipf-like weights over
    a shuffled order with a quarter of the groups empty, including the first, a middle one and the last."""
    import numpy as np
    if load == "balanced":
        base = [M // G] * G
        for i in range(M - sum(base)):
            base[i] += 1
        return base
    rng = np.random.RandomState(seed)
    w = 1.0 / np.arange(1, G + 1) ** 1.1
    rng.shuffle(w)
    empty = set(rng.choice(G, size=max(1, G // 4), replace=False).tolist()) | {0, G // 2, G - 1}
    for i in empty:
        w[i] = 0.0
    raw = np.floor(w / w.sum() * M).astype(int)
    live = [i for i in range(G) if i not in empty]
    raw[live[0]] += M - raw.sum()
    return raw.tolist()
