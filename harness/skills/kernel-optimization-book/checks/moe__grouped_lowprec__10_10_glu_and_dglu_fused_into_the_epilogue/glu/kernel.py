"""One Triton GEMM mainloop with switchable epilogues, the arms of check_1.

Forward (fc1): x[M, K] @ w1[2I, K]^T, gate = columns [0, I), up = [I, 2I). One program computes a BM x BN/2 tile of
gate and the same tile of up (two accumulators), so every forward mode runs the identical mainloop.
  FWD mode 0  bare:      store pre-activation h[M, 2I]                     (a GEMM with no epilogue work)
  FWD mode 1  glu:       store h[M, 2I] and act = silu(gate) * up [M, I]   (training forward: the third stream)
  FWD mode 2  act only:  store act [M, I]                                  (inference form)
Backward (fc2 dgrad): da[M, I] = dy[M, K] @ w2[I, K]^T, one accumulator per BM x BN tile.
  BWD mode 0  bare:      store da [M, I]
  BWD mode 1  dglu:      read h at the tile's gate and up columns after the K loop, store dh[M, 2I] (da never reaches HBM)
  BWD mode 2  dglu, h prefetched: the same, h loaded before the K loop (held in registers through it)
Unfused references: fwd mode 0 + aiter.silu_and_mul; bwd mode 0 + dswiglu_kernel below.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _remap_xcd(pid, grid, NUM_XCDS: tl.constexpr = 8):
    # consecutive tiles on one XCD (aiter's remap_xcd): neighbours share A rows and B columns in that XCD's L2
    per = (grid + NUM_XCDS - 1) // NUM_XCDS
    tall = grid % NUM_XCDS
    if tall == 0:
        tall = NUM_XCDS
    xcd = pid % NUM_XCDS
    local = pid // NUM_XCDS
    if xcd < tall:
        pid = xcd * per + local
    else:
        pid = tall * per + (xcd - tall) * (per - 1) + local
    return pid


def _fwd(x_ptr, w_ptr, h_ptr, a_ptr, M, N2, K, I,
         s_xm, s_wn, s_hm, s_hn, s_am, s_an,
         MODE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr,
         EVEN_K: tl.constexpr):
    pid = tl.program_id(0)
    HN: tl.constexpr = BN // 2
    npm = tl.cdiv(M, BM)
    npn = tl.cdiv(I, HN)
    pid = _remap_xcd(pid, npm * npn)
    width = GM * npn
    gid = pid // width
    first = gid * GM
    gsz = min(npm - first, GM)
    pm = first + (pid % width) % gsz
    pn = (pid % width) // gsz
    rm = (pm * BM + tl.arange(0, BM)) % M
    rn = (pn * HN + tl.arange(0, HN)) % I
    rk = tl.arange(0, BK)
    xp = x_ptr + rm[:, None].to(tl.int64) * s_xm + rk[None, :]
    g_p = w_ptr + rn[None, :].to(tl.int64) * s_wn + rk[:, None]
    u_p = w_ptr + (rn[None, :] + I).to(tl.int64) * s_wn + rk[:, None]
    acc_g = tl.zeros((BM, HN), dtype=tl.float32)
    acc_u = tl.zeros((BM, HN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        if EVEN_K:
            a = tl.load(xp)
            bg = tl.load(g_p)
            bu = tl.load(u_p)
        else:
            km = rk < K - k * BK
            a = tl.load(xp, mask=km[None, :], other=0.0)
            bg = tl.load(g_p, mask=km[:, None], other=0.0)
            bu = tl.load(u_p, mask=km[:, None], other=0.0)
        acc_g = tl.dot(a, bg, acc=acc_g)
        acc_u = tl.dot(a, bu, acc=acc_u)
        xp += BK
        g_p += BK
        u_p += BK
    om = pm * BM + tl.arange(0, BM)
    on = pn * HN + tl.arange(0, HN)
    msk = (om[:, None] < M) & (on[None, :] < I)
    if MODE != 2:
        hp = h_ptr + om[:, None].to(tl.int64) * s_hm + on[None, :] * s_hn
        tl.store(hp, acc_g.to(tl.bfloat16), mask=msk)
        tl.store(hp + I * s_hn, acc_u.to(tl.bfloat16), mask=msk)
    if MODE != 0:
        g = acc_g.to(tl.bfloat16).to(tl.float32)   # silu of the stored (rounded) pre-activation, as the unfused path
        u = acc_u.to(tl.bfloat16).to(tl.float32)
        act = g / (1.0 + tl.exp(-g)) * u
        ap = a_ptr + om[:, None].to(tl.int64) * s_am + on[None, :] * s_an
        tl.store(ap, act.to(tl.bfloat16), mask=msk)


def _bwd(dy_ptr, w_ptr, h_ptr, d_ptr, M, I, K,
         s_ym, s_wn, s_hm, s_dm, s_dn,
         MODE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr,
         EVEN_K: tl.constexpr):
    pid = tl.program_id(0)
    npm = tl.cdiv(M, BM)
    npn = tl.cdiv(I, BN)
    pid = _remap_xcd(pid, npm * npn)
    width = GM * npn
    gid = pid // width
    first = gid * GM
    gsz = min(npm - first, GM)
    pm = first + (pid % width) % gsz
    pn = (pid % width) // gsz
    rm = (pm * BM + tl.arange(0, BM)) % M
    rn = (pn * BN + tl.arange(0, BN)) % I
    rk = tl.arange(0, BK)
    yp = dy_ptr + rm[:, None].to(tl.int64) * s_ym + rk[None, :]
    wp = w_ptr + rn[None, :].to(tl.int64) * s_wn + rk[:, None]
    om = pm * BM + tl.arange(0, BM)
    on = pn * BN + tl.arange(0, BN)
    msk = (om[:, None] < M) & (on[None, :] < I)
    hp = h_ptr + om[:, None].to(tl.int64) * s_hm + on[None, :]
    if MODE == 2:  # dglu with the pre-activation loaded before the K loop: its read hides under the mainloop
        g0 = tl.load(hp, mask=msk, other=0.0)
        u0 = tl.load(hp + I, mask=msk, other=0.0)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        if EVEN_K:
            a = tl.load(yp)
            b = tl.load(wp)
        else:
            km = rk < K - k * BK
            a = tl.load(yp, mask=km[None, :], other=0.0)
            b = tl.load(wp, mask=km[:, None], other=0.0)
        acc = tl.dot(a, b, acc=acc)
        yp += BK
        wp += BK
    if MODE == 0:
        dp = d_ptr + om[:, None].to(tl.int64) * s_dm + on[None, :] * s_dn
        tl.store(dp, acc.to(tl.bfloat16), mask=msk)
    else:
        da = acc.to(tl.bfloat16).to(tl.float32)
        if MODE == 2:
            g = g0.to(tl.float32)
            u = u0.to(tl.float32)
        else:
            g = tl.load(hp, mask=msk, other=0.0).to(tl.float32)
            u = tl.load(hp + I, mask=msk, other=0.0).to(tl.float32)
        sg = 1.0 / (1.0 + tl.exp(-g))
        dg = da * u * sg * (1.0 + g * (1.0 - sg))
        du = da * g * sg
        dp = d_ptr + om[:, None].to(tl.int64) * s_dm + on[None, :] * s_dn
        tl.store(dp, dg.to(tl.bfloat16), mask=msk)
        tl.store(dp + I * s_dn, du.to(tl.bfloat16), mask=msk)


@triton.jit
def dswiglu_kernel(da_ptr, h_ptr, d_ptr, M, I, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = col < I
    base = row.to(tl.int64)
    da = tl.load(da_ptr + base * I + col, mask=m, other=0.0).to(tl.float32)
    g = tl.load(h_ptr + base * 2 * I + col, mask=m, other=0.0).to(tl.float32)
    u = tl.load(h_ptr + base * 2 * I + I + col, mask=m, other=0.0).to(tl.float32)
    sg = 1.0 / (1.0 + tl.exp(-g))
    tl.store(d_ptr + base * 2 * I + col, (da * u * sg * (1.0 + g * (1.0 - sg))).to(tl.bfloat16), mask=m)
    tl.store(d_ptr + base * 2 * I + I + col, (da * g * sg).to(tl.bfloat16), mask=m)


fwd_kernel = triton.jit(_fwd)
# the same source with the output column stride left unspecialized: the compiler cannot prove the columns
# contiguous and stores each bf16 element alone (the "unpaired" store of the fused glu epilogue)
fwd_kernel_scalar_store = triton.jit(_fwd, do_not_specialize=["s_hn", "s_an"])
bwd_kernel = triton.jit(_bwd)


def fwd(x, w1, h, act, mode, cfg, scalar_store=False, waves_per_eu=None):
    """cfg = (BM, BN, BK, GM, num_warps, num_stages, waves_per_eu); BN spans gate and up together."""
    M, K = x.shape
    I = w1.shape[0] // 2
    BM, BN, BK, GM, nw, ns, wpe = cfg
    if waves_per_eu is not None:
        wpe = waves_per_eu
    grid = (triton.cdiv(M, BM) * triton.cdiv(I, BN // 2),)
    kern = fwd_kernel_scalar_store if scalar_store else fwd_kernel
    hh = h if h is not None else act
    aa = act if act is not None else h
    kern[grid](x, w1, hh, aa, M, 2 * I, K, I, x.stride(0), w1.stride(0), hh.stride(0), hh.stride(1),
               aa.stride(0), aa.stride(1), MODE=mode, BM=BM, BN=BN, BK=BK, GM=GM, EVEN_K=K % BK == 0, num_warps=nw,
               num_stages=ns, waves_per_eu=wpe, matrix_instr_nonkdim=16)


def bwd(dy, w2t, h, out, mode, cfg):
    """w2t: [I, K] (fc2's weight as dgrad reads it, K = model dim)."""
    M, K = dy.shape
    I = w2t.shape[0]
    BM, BN, BK, GM, nw, ns, wpe = cfg
    grid = (triton.cdiv(M, BM) * triton.cdiv(I, BN),)
    bwd_kernel[grid](dy, w2t, h, out, M, I, K, dy.stride(0), w2t.stride(0), h.stride(0),
                     out.stride(0), out.stride(1), MODE=mode, BM=BM, BN=BN, BK=BK, GM=GM, EVEN_K=K % BK == 0, num_warps=nw,
                     num_stages=ns, waves_per_eu=wpe, matrix_instr_nonkdim=16)


def dswiglu(da, h, out):
    M, I = da.shape
    dswiglu_kernel[(M, triton.cdiv(I, 1024))](da, h, out, M, I, BLOCK=1024, num_warps=4)
