"""A 2D-band tile order on bandgemm.Problem: inside a band of GROUP_M M blocks, the N tiles are walked in chunks of
GROUP_N columns (column-major inside a chunk), so a chunk's B columns stay resident while the band's rows pass;
GROUP_N = all N is bandgemm's 1D band that sweeps all of N for each band. Same tile code, same tiles."""
import torch
import bandgemm as bg


def arm(prob, group_m, group_n, placement="slices"):
    BM, BN = prob.BM, prob.BN
    nt = prob.N // BN
    tg, tm0, tm1, tn0 = [], [], [], []
    for g in range(prob.G):
        a, b = prob.offs[g], prob.offs[g + 1]
        for band in range(0, prob.mblocks[g], group_m):
            size = min(group_m, prob.mblocks[g] - band)
            for c0 in range(0, nt, group_n):
                for n in range(c0, min(c0 + group_n, nt)):
                    for m in range(band, band + size):
                        tg.append(g); tm0.append(a + m * BM); tm1.append(b); tn0.append(n * BN)
    T = len(tg)
    perm = bg.slices(T) if placement == "slices" else bg.identity(T)
    dev = lambda v: torch.tensor(v, dtype=torch.int32, device=prob.device)
    p, tg, tm0, tm1, tn0 = dev(perm), dev(tg), dev(tm0), dev(tm1), dev(tn0)
    nn = prob.layout == "nn"
    def call():
        bg._gemm[(T,)](prob.x, prob.w, prob.y, p, tg, tm0, tm1, tn0, prob.N, prob.K,
                       NN=nn, BM=BM, BN=BN, BK=prob.BK, num_warps=8, num_stages=2)
        return prob.y
    return call
