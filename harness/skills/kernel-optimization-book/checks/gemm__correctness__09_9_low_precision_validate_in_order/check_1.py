"""gemm/correctness.md §9 "Low precision: validate in order", line 256 (E15):
"A tail phase of a grouped MXFP4 GEMM that kept reusing the scales from two phases earlier read 49.6 dB with
`randn`-derived scales and 11-14 dB the moment the exponents were random."
(and the rule of lines 252-255 it illustrates: random E8M0 exponents, not randn-derived scales; N(0,1) 32-blocks
fall on two adjacent exponents, about three in four on one.)

The evidence's kernel (gpt-oss MXFP4 grouped GEMM fwd/dgrad, emit_peel_fold) is in no repository here. The relation
is one of the probe, not of the kernel: an MXFP4 GEMM whose last K phase multiplies the right FP4 codes by the scales
of the phase two before it. This check builds that GEMM exactly (FP4 codes and E8M0 scales dequantized in fp64 on
the GPU: every product is exact) with and without the bug, and reads the SNR of the buggy output against the right
one, under the two scale generators, over K, the share of K the tail covers, and a third generator: randn data with a
per-row / per-column magnitude spread (real activations and weights). Readings are SNRs in dB over 6 seeds, not times.
"""
import math
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__correctness__09_9_low_precision_validate_in_order", "page": "gemm/correctness.md",
        "statements": [256, 254]}

FP4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
SEEDS = range(6)
M = N = 256


def quant_mx(x):
    """OCP MX: per 32-block shared exponent floor(log2 amax) - 2, elements rounded to the E2M1 grid (saturating)."""
    import torch
    rows, k = x.shape
    blocks = x.view(rows, k // 32, 32)
    amax = blocks.abs().amax(-1).clamp_min(2.0 ** -126)
    e = torch.floor(torch.log2(amax)) - 2
    e = e.clamp(-127, 127)
    scaled = blocks / torch.exp2(e)[..., None]
    grid = torch.tensor(FP4, dtype=x.dtype, device=x.device)
    mag = scaled.abs().clamp(max=6.0)
    idx = (mag[..., None] - grid).abs().argmin(-1)
    codes = grid[idx] * torch.sign(scaled)
    return codes, e  # codes (rows, kb, 32) on the FP4 grid, e (rows, kb) unbiased exponents


def gemm(ca, ea, cb, eb):
    import torch
    a = (ca * torch.exp2(ea)[..., None]).flatten(1)
    b = (cb * torch.exp2(eb)[..., None]).flatten(1)
    return a @ b.T


def snr(ref, got):
    noise = float(((got - ref) ** 2).sum())
    sig = float((ref ** 2).sum())
    return math.inf if noise == 0 else 10 * math.log10(sig / noise)


def make(gen, k, seed, sigma=1.0):
    import torch
    g = torch.Generator(device="cuda").manual_seed(seed)
    a = sigma * torch.randn(M, k, generator=g, device="cuda", dtype=torch.float64)
    b = sigma * torch.randn(N, k, generator=g, device="cuda", dtype=torch.float64)
    if gen == "randn_rowspread":   # per-row/col magnitude spread of 2^U(-4,4) (activations, weights with outliers)
        a = a * torch.exp2(torch.rand(M, 1, generator=g, device="cuda", dtype=torch.float64) * 8 - 4)
        b = b * torch.exp2(torch.rand(N, 1, generator=g, device="cuda", dtype=torch.float64) * 8 - 4)
    ca, ea = quant_mx(a)
    cb, eb = quant_mx(b)
    if gen == "random_e8m0":       # the page's probe: E8M0 bytes torch.randint(122, 132), i.e. exponents -5..4
        ea = (torch.randint(122, 132, ea.shape, generator=g, device="cuda") - 127).double()
        eb = (torch.randint(122, 132, eb.shape, generator=g, device="cuda") - 127).double()
    return ca, ea, cb, eb


def stale(e, tail_blocks, phase_blocks):
    """The tail's scale blocks take the scales of the same position two phases earlier."""
    e = e.clone()
    kb_ = e.shape[1]
    for j in range(kb_ - tail_blocks, kb_):
        e[:, j] = e[:, j - 2 * phase_blocks]
    return e


# (K, tail elements, phase elements, original?) - gpt-oss hidden 2880 with a tail of half a 256-wide K block;
# a short K where the tail is a large share, and long K where it is a small one.
PLACES = [(2880, 128, 256, True), (1024, 128, 256, False), (1024, 256, 256, False), (7168, 128, 256, False),
          (7168, 1024, 1024, False), (16384, 128, 256, False)]
GENS = ["randn_scales", "random_e8m0", "randn_rowspread"]


def run():
    import torch
    points = []
    with kb.card():
        # line 254: exponent spread of 32-element N(0,1) blocks
        ca, ea = quant_mx(torch.randn(4096, 4096, device="cuda", dtype=torch.float64,
                                      generator=torch.Generator(device="cuda").manual_seed(1)))
        vals, counts = torch.unique(ea, return_counts=True)
        frac = sorted((counts.double() / counts.sum()).tolist(), reverse=True)
        points.append(kb.value({"op": "mxfp4_probe", "data": "randn N(0,1)", "block": 32},
                               [100 * frac[0]], what="% of 32-blocks on the most common exponent", unit="%",
                               claimed=75.0, tolerance_pct=10.0, line=254))
        points.append(kb.value({"op": "mxfp4_probe", "data": "randn N(0,1)", "block": 32},
                               [100 * (frac[0] + frac[1])], what="% of 32-blocks on the two most common exponents",
                               unit="%", claimed=100.0, tolerance_pct=5.0, line=254))
        # the split of line 254 depends on the data's sigma: the amax of 32 N(0,sigma) values spans less than one
        # binade, so where the binade edge falls moves the share on one exponent; and with it the bug's SNR
        for sigma in (1.0, 1.25, 1.5, 0.75):
            g = torch.Generator(device="cuda").manual_seed(2)
            _, ea = quant_mx(sigma * torch.randn(2048, 4096, device="cuda", dtype=torch.float64, generator=g))
            _, counts = torch.unique(ea, return_counts=True)
            top = float(counts.max()) / float(counts.sum())
            pl = {"op": "mxfp4_probe", "data": f"randn N(0,{sigma})", "block": 32}
            points.append(kb.value(pl, [100 * top], what="% of 32-blocks on the most common exponent", unit="%",
                                   claimed=75.0 if sigma == 1.0 else None, line=254))
            bug = []
            for s_ in SEEDS:
                ca, ea, cb, eb = make("randn_scales", 2880, 7 + s_, sigma)
                ref = gemm(ca, ea, cb, eb)
                bug.append(snr(ref, gemm(ca, stale(ea, 4, 8), cb, stale(eb, 4, 8))))
            points.append(kb.value({"op": "mxfp4_gemm_probe", "k": 2880, "m": M, "n": N, "tail_k": 128,
                                    "phase_k": 256, "scales": f"randn_scales sigma={sigma}",
                                    "bug": "tail reuses scales of 2 phases earlier (A and B)"}, bug,
                                   what="SNR of the stale-scale GEMM against the right one", unit="dB", line=256))
        for k, tail, phase, orig in PLACES:
            for gen in GENS:
                bug, both_ok = [], []
                for s in SEEDS:
                    ca, ea, cb, eb = make(gen, k, 1000 * k + s)
                    ref = gemm(ca, ea, cb, eb)
                    tb, pb = tail // 32, phase // 32
                    bug.append(snr(ref, gemm(ca, stale(ea, tb, pb), cb, stale(eb, tb, pb))))
                    both_ok.append(snr(ref, gemm(ca, ea, cb, eb)))
                place = {"op": "mxfp4_gemm_probe", "k": k, "m": M, "n": N, "tail_k": tail, "phase_k": phase,
                         "scales": gen, "bug": "tail reuses scales of 2 phases earlier (A and B)"}
                claimed = 49.6 if (orig and gen == "randn_scales") else (12.0 if (orig and gen == "random_e8m0") else None)
                points.append(kb.value(place, bug, what="SNR of the stale-scale GEMM against the right one",
                                       unit="dB", claimed=claimed, tolerance_pct=15.0, original=orig, line=256))
                if k == 2880 and gen == "randn_scales":   # control: the right GEMM computed twice
                    points.append(kb.value({**place, "bug": "none (control)"}, [min(x, 400.0) for x in both_ok],
                                           what="SNR of the right GEMM against itself (capped at 400)", unit="dB",
                                           control=True, line=256))
    return {"points": points,
            "finding": "SNR of an MXFP4 GEMM whose tail K phase reuses the scales of two phases earlier, by scale "
                       "generator: randn-derived scales hide it (high dB), random E8M0 exponents expose it."}


if __name__ == "__main__":
    import json
    r = run()
    for line in kb.verdict_lines(r["points"]):
        print(line)
