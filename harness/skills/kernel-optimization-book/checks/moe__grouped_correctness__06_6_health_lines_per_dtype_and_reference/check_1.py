"""moe/grouped_correctness.md, section 6 "Health lines per dtype and reference".

line 95 (E5, E6): "Separate a test's minimum line from the kernel's clean band. Minimum lines (10 dB for fp4 in some
  test suites) sit far below a correct kernel ... One MXFP4 grouped NT kernel's clean band against the dequantized
  reference was 55.38-55.53 dB ...; a race that corrupted half of a boundary tile read 36-41 dB ... and still passed
  a 10 dB minimum."
line 101 (unmarked): "Pick the reference that can see the error. Against an fp32 reference of the unquantized
  operands, an MXFP4 grouped NT output reads mostly quantization loss; an error smaller than the quantization noise
  is invisible there. Use the dequantized operands."
line 104 (E8): "Healthy FlyDSL fp8 grouped GEMMs read about 56 dB with rowwise scales and 40-47 dB with tensorwise
  scales; ... below 54 dB was treated as corrupted ..."

The Turbo-fork training grouped GEMMs of the evidence are not on this machine. The relations are numerics of the
output, the same for one group as for many: measured here on aiter's own MXFP4 GEMM (aiter.gemm_a4w4, asm, B
preshuffled) and aiter's Triton fp8 GEMM (per-row/per-column or per-tensor scales), on gpt-oss-like shapes.
The ruler is SNR in dB of the bf16 output, 10*log10(sum ref^2 / sum (out-ref)^2), against
  deq: fp32 products of the dequantized operands (what the kernel was given)
  unq: fp32 products of the unquantized bf16 operands.
The "race" fault is applied to the real kernel's output: the contribution of one K block (256) is removed from
half (64 columns) of the last 128x128 output tile, which is what a kernel that skipped one fill of that body gives.
Readings at a place are 3 input seeds.
"""
import sys; sys.path.insert(0, "/exp")
import math

import kbcheck as kb

META = {"order": "moe__grouped_correctness__06_6_health_lines_per_dtype_and_reference",
        "page": "moe/grouped_correctness.md", "statements": [95, 101, 104]}

SEEDS = (0, 1, 2)
# (m, n, k): fc1/fc2-like of gpt-oss (2880 rounded to 3072 for the asm kernel's K/N steps), a small m, a large
# output (dilutes a local fault), a deep K
FP4_PLACES = [(2048, 6144, 3072), (2048, 3072, 3072), (64, 3072, 3072), (16384, 6144, 3072), (65536, 6144, 3072), (2048, 4096, 7168)]
FP8_PLACES = [(2048, 6144, 3072), (64, 3072, 3072), (16384, 6144, 3072), (2048, 4096, 7168)]


def snr(out, ref):
    a, b = out.double(), ref.double()
    noise = float(((a - b) ** 2).sum())
    return math.inf if noise == 0 else 10 * math.log10(float((b * b).sum()) / noise)


def inject_fault(out, xd, wd, bk=256):
    """Drop one K block's contribution from half of the last 128x128 output tile."""
    bad = out.float().clone()
    m, n = out.shape
    r0, c0 = max(0, m - 128), max(0, (n // 128 - 1) * 128)
    k0 = 0
    part = xd[r0:m, k0:k0 + bk] @ wd[c0:c0 + 64, k0:k0 + bk].T
    bad[r0:m, c0:c0 + 64] -= part
    return bad.to(out.dtype)


def small_fault(out, ref_d, rel=0.3):
    """An error smaller than MXFP4 quantization noise but far above the kernel's own: 1% of outputs off by rel*rms."""
    import torch
    g = torch.Generator(device=out.device).manual_seed(7)
    bad = out.float().clone()
    mask = torch.rand(out.shape, generator=g, device=out.device) < 0.01
    rms = float(ref_d.float().pow(2).mean().sqrt())
    bad[mask] += rel * rms
    return bad.to(out.dtype)


def fp4_readings(m, n, k, seed):
    import torch
    import aiter
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility import fp4_utils as F

    torch.manual_seed(seed)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.05
    xq, xs = F.dynamic_mxfp4_quant(x)
    wq, ws = F.dynamic_mxfp4_quant(w)

    def deq(q, s):
        v = F.mxfp4_to_f32(q)
        return (v.view(v.shape[0], -1, 32) * F.e8m0_to_f32(s).view(v.shape[0], -1, 1)).view(v.shape[0], -1)

    xd, wd = deq(xq, xs), deq(wq, ws)
    ref_d, ref_u = xd @ wd.T, x.float() @ w.float().T
    run = lambda: aiter.gemm_a4w4(xq, shuffle_weight(wq, layout=(16, 16)), F.e8m0_shuffle(xs), F.e8m0_shuffle(ws),
                                  dtype=torch.bfloat16, bpreshuffle=True)
    out = run()
    again = run()
    torch.cuda.synchronize()
    race = inject_fault(out, xd, wd)
    small = small_fault(out, ref_d)
    r = {"clean_deq": snr(out, ref_d), "clean_unq": snr(out, ref_u), "race_deq": snr(race, ref_d),
         "race_unq": snr(race, ref_u), "small_deq": snr(small, ref_d), "small_unq": snr(small, ref_u),
         "repeat": snr(again, out)}
    del x, w, xd, wd, ref_d, ref_u, out, again, race, small
    torch.cuda.empty_cache()
    return r


def fp8_readings(m, n, k, seed, spread):
    """spread: sigma of a log-normal per-row magnitude of the activations (0 = plain randn)."""
    import torch
    import aiter
    from aiter.ops.triton.gemm.basic.gemm_a8w8 import gemm_a8w8

    fp8 = aiter.dtypes.fp8
    torch.manual_seed(seed)
    x = torch.randn(m, k, device="cuda", dtype=torch.float32)
    if spread:
        x = x * torch.exp(spread * torch.randn(m, 1, device="cuda"))
    x = x.to(torch.bfloat16)
    w = (torch.randn(n, k, device="cuda", dtype=torch.float32) * 0.05).to(torch.bfloat16)
    ref_u = x.float() @ w.float().T
    r = {}
    for mode in ("row", "tensor"):
        if mode == "row":
            xs = x.float().abs().amax(1, keepdim=True) / 448
            ws = w.float().abs().amax(1, keepdim=True) / 448
        else:
            xs = (x.float().abs().amax() / 448).reshape(1, 1).expand(m, 1).contiguous()
            ws = (w.float().abs().amax() / 448).reshape(1, 1).expand(n, 1).contiguous()
        xq, wq = (x.float() / xs).to(fp8), (w.float() / ws).to(fp8)
        out = gemm_a8w8(xq, wq, xs, ws.reshape(1, n), dtype=torch.bfloat16)
        torch.cuda.synchronize()
        ref_d = (xq.float() * xs) @ (wq.float() * ws).T
        r[f"{mode}_deq"] = snr(out, ref_d)
        r[f"{mode}_unq"] = snr(out, ref_u)
        del xq, wq, out, ref_d
    del x, w, ref_u
    torch.cuda.empty_cache()
    return r


def run():
    points = []
    with kb.card():
        fp4 = {p: [fp4_readings(*p, s) for s in SEEDS] for p in FP4_PLACES}
        fp8 = {(p, sp): [fp8_readings(*p, s, sp) for s in SEEDS] for p in FP8_PLACES for sp in (0.0, 1.5, 3.0)}

    for (m, n, k), rs in fp4.items():
        place = {"op": "gemm_mxfp4", "kernel": "aiter gemm_a4w4 asm", "m": m, "n": n, "k": k}
        orig = (m, n, k) == FP4_PLACES[0]
        col = lambda key: [r[key] for r in rs]
        points.append(kb.value({**place, "ref": "dequantized"}, col("clean_deq"), unit="dB", claimed=55.45,
                               tolerance_pct=2.0, what="clean SNR, MXFP4 GEMM vs dequantized-operand fp32 ref",
                               original=orig, line=95))
        points.append(kb.value({**place, "ref": "dequantized", "fault": "half boundary tile, one K fill dropped"},
                               col("race_deq"), unit="dB", claimed=38.5, tolerance_pct=10.0,
                               what="SNR with a dropped-fill race on half of the last 128x128 tile", line=95))
        points.append(kb.value({**place, "ref": "unquantized"}, col("clean_unq"), unit="dB",
                               what="clean SNR vs unquantized-operand fp32 ref (quantization loss)", line=101))
        points.append(kb.value({**place, "ref": "unquantized", "fault": "half boundary tile, one K fill dropped"},
                               col("race_unq"), unit="dB", what="race SNR vs unquantized ref", line=101))
        points.append(kb.value({**place, "ref": "dequantized", "fault": "1% outputs +0.3 rms"}, col("small_deq"),
                               unit="dB", what="SNR with an error below quantization noise, dequantized ref", line=101))
        points.append(kb.value({**place, "ref": "unquantized", "fault": "1% outputs +0.3 rms"}, col("small_unq"),
                               unit="dB", what="SNR with an error below quantization noise, unquantized ref", line=101))
        if orig:
            points.append(kb.value({**place, "control": "same kernel, same inputs, two calls"}, col("repeat"),
                                   unit="dB", what="control: SNR of a second call against the first (inf = "
                                   "bitwise equal)", control=True, line=95))

    for ((m, n, k), sp), rs in fp8.items():
        orig = (m, n, k) == FP8_PLACES[0] and sp == 0.0
        for mode, claimed in (("row", 56.0), ("tensor", 43.5)):
            place = {"op": "gemm_fp8", "kernel": "aiter triton gemm_a8w8", "scales": mode + "wise",
                     "m": m, "n": n, "k": k, "act_row_spread_sigma": sp}
            points.append(kb.value({**place, "ref": "dequantized"}, [r[f"{mode}_deq"] for r in rs], unit="dB",
                                   claimed=claimed, tolerance_pct=4.0 if mode == "row" else 8.0, original=orig,
                                   what=f"clean SNR, fp8 {mode}wise vs dequantized ref", line=104))
            points.append(kb.value({**place, "ref": "unquantized"}, [r[f"{mode}_unq"] for r in rs], unit="dB",
                                   claimed=claimed, tolerance_pct=4.0 if mode == "row" else 8.0,
                                   what=f"clean SNR, fp8 {mode}wise vs unquantized ref", line=104))

    o = fp4[FP4_PLACES[0]]
    finding = (f"MXFP4 gemm_a4w4 reads {min(r['clean_deq'] for r in o):.2f}-{max(r['clean_deq'] for r in o):.2f} dB vs "
               f"the dequantized ref and {o[0]['clean_unq']:.1f} dB vs the unquantized one; a dropped fill on half a "
               f"boundary tile reads {o[0]['race_deq']:.1f} dB (deq) / {o[0]['race_unq']:.2f} dB (unq) at "
               f"{FP4_PLACES[0]}; see points for how the race's SNR scales with output size")
    return {"points": points, "finding": finding}
