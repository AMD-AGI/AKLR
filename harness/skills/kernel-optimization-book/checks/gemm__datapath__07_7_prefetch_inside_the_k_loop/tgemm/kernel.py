"""A bf16 NT GEMM in Triton (out = a @ b.T, b (n, k)) with the tile-order knobs of gemm/schedule_and_locality.md §2,
the structure of the page's Triton evidence (E39-E41): Turbo's `xcd_remap_pid` then `block_mn`.

  NX      xcd_remap_pid over NX XCDs: workgroup id p -> x * (G // NX) + min(x, G % NX) + p // NX with x = p % NX,
          so each of the NX id classes gets a contiguous run of logical tiles. NX = 1 is the identity: the hardware's
          round-robin deal puts consecutive logical tiles on consecutive XCDs.
  GM, GN  block_mn: GN = 0 is the 1D GROUP_M band (GM tile rows, walked column by column); GN > 0 a 2D super-tile of
          GM x GN tiles, row-major inside, super-tiles row-major.
  PHASE   the logical tile id is rotated by PHASE (mod G) after the remap: moves where each XCD's window of
          co-resident workgroups starts inside the band.
  PERSIST 0: one tile a workgroup. P > 0: P workgroups loop over the tiles; STRIDE 0 walks work ids w, w + P, ...
          (strides by the grid), STRIDE 1 walks a consecutive chunk of work ids per workgroup. The remap is applied
          to the work id. STRIDE 2 walks a consecutive chunk of post-remap tiles: the workgroup's chunk is
          xcd_remap_pid(pid) over the P workgroups, so each XCD runs a contiguous run of chunks.
Every order is a bijection of the tiles, and K is summed in the same order for every tile: outputs are bitwise equal.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _tile(w, G, tm, tn, NX: tl.constexpr, GM: tl.constexpr, GN: tl.constexpr, PHASE: tl.constexpr):
    if NX > 1:
        x = w % NX
        w = x * (G // NX) + tl.minimum(x, G % NX) + w // NX
    if PHASE > 0:
        w = (w + PHASE) % G
    if GN == 0:
        in_band = GM * tn
        first = (w // in_band) * GM
        size = tl.minimum(tm - first, GM)
        pm = first + (w % in_band) % size
        pn = (w % in_band) // size
    else:
        # 2D super-tiles of GM x GN, row-major; the last super-row and super-column are clipped
        sm0 = (w // (GM * tn)) * GM
        hm = tl.minimum(tm - sm0, GM)
        r0 = w - sm0 * tn
        sn0 = (r0 // (hm * GN)) * GN
        hn = tl.minimum(tn - sn0, GN)
        r = r0 - sn0 * hm
        pm = sm0 + r // hn
        pn = sn0 + r % hn
    return pm, pn


@triton.jit
def _gemm(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, NX: tl.constexpr,
          GM: tl.constexpr, GN: tl.constexpr, PHASE: tl.constexpr, PERSIST: tl.constexpr, STRIDE: tl.constexpr):
    tm = tl.cdiv(M, BM)
    tn = tl.cdiv(N, BN)
    G = tm * tn
    pid = tl.program_id(0)
    if PERSIST == 0:
        lo = pid
        hi = pid + 1
        step = 1
    else:
        if STRIDE == 0:
            lo = pid
            hi = G
            step = PERSIST
        else:
            per = G // PERSIST
            rem = G % PERSIST
            q = pid
            if STRIDE == 2:
                x = pid % NX
                q = x * (PERSIST // NX) + tl.minimum(x, PERSIST % NX) + pid // NX
            lo = q * per + tl.minimum(q, rem)
            hi = lo + per + (q < rem).to(tl.int32)
            step = 1
    for w in range(lo, hi, step):
        if STRIDE == 2:
            pm, pn = _tile(w, G, tm, tn, 1, GM, GN, PHASE)
        else:
            pm, pn = _tile(w, G, tm, tn, NX, GM, GN, PHASE)
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        a_ptr = A + rm[:, None].to(tl.int64) * K + rk[None, :]
        b_ptr = B + rn[:, None].to(tl.int64) * K + rk[None, :]
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            a = tl.load(a_ptr, mask=(rm[:, None] < M), other=0.0)
            b = tl.load(b_ptr, mask=(rn[:, None] < N), other=0.0)
            acc += tl.dot(a, tl.trans(b))
            a_ptr += BK
            b_ptr += BK
        c_ptr = C + rm[:, None].to(tl.int64) * N + rn[None, :]
        tl.store(c_ptr, acc.to(C.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))


def gemm(a, b, out, *, nx=8, gm=4, gn=0, phase=0, persist=0, stride=0, bm=256, bn=128, bk=64, warps=8, stages=2):
    m, k = a.shape
    n = b.shape[0]
    assert k % bk == 0
    tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    grid = (persist if persist else tiles,)
    _gemm[grid](a, b, out, m, n, k, bm, bn, bk, nx, gm, gn, phase, persist, stride,
                num_warps=warps, num_stages=stages, matrix_instr_nonkdim=16, kpack=1)
    return out


def run(*, a, b, trans_b, bias, out_dtype, out, **knobs):
    if not trans_b or bias is not None:
        raise NotImplementedError("NT bf16 GEMM without bias only")
    return gemm(a, b, out, **knobs)
