"""attention/mfma_layout.md, section "8. fp8 MFMAs", line 191 (evidence E20):

  "Treat accuracy as a budget: error powers of independent quantizations add. In a PyTorch model of the forward's
  P, e5m2 is ~6 dB worse than e4m3; fp8 P at D = 64 is estimated near 27.6 dB, below the forward's 48 dB gate."

E20 is a PyTorch model, not a kernel, so this check is one too (CPU, float64 reference, no GPU timing). The model of
the forward: S = Q K^T / sqrt(D) (times a sharpness factor), P = exp(S - rowmax) quantized one way or another,
O = (P_q V) / rowsum(P_q) (numerator and denominator share the quantized P, as the kernel of E13 does). SNR of O
against the float64 O of unquantized P. fp8 P uses a per-row scale that maps the row max (1.0) to the format's
largest finite value (448 for e4m3, 57344 for e5m2); E20 found per-row and per-tile scales equal for e4m3.

Additivity: the noise power of O with two quantizations at once (P to e4m3 and V to e4m3) against the sum of the
noise powers of each alone; 1.0 means the powers add.
"""
import math
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb
import torch

META = {"order": "attention__mfma_layout__08_8_fp8_mfmas", "page": "attention/mfma_layout.md", "statements": [191]}
D, SQ = 64, 256


def quant(x, dtype, scale=1.0):
    return (x * scale).to(dtype).to(torch.float64) / scale


def forward(q, k, v, sharp, p_mode, v_mode=None):
    s = (q @ k.T) / math.sqrt(D) * sharp
    p = torch.exp(s - s.max(dim=1, keepdim=True).values)
    if p_mode == "bf16":
        p = quant(p, torch.bfloat16)
    elif p_mode == "e4m3":
        p = quant(p, torch.float8_e4m3fn, 448.0)
    elif p_mode == "e5m2":
        p = quant(p, torch.float8_e5m2, 57344.0)
    if v_mode == "e4m3":
        scale = 448.0 / v.abs().max()
        v = quant(v, torch.float8_e4m3fn, scale)
    return (p @ v) / p.sum(dim=1, keepdim=True)


def noise(out, ref):
    return ((out - ref) ** 2).sum().item(), (ref ** 2).sum().item()


def snr(out, ref):
    n, s = noise(out, ref)
    return 10 * math.log10(s / n)


def run():
    points = []
    for skv, sharp in ((8192, 1.0), (1024, 1.0), (8192, 4.0), (512, 4.0), (8192, 0.25)):
        place = {"op": "attention_forward_model", "head_dim": D, "kv_rows": skv, "logit_std": sharp,
                 "p_scale": "per-row"}
        readings = {m: [] for m in ("bf16", "e4m3", "e5m2")}
        gaps, additivity, p_v_both = [], [], []
        for seed in range(5):
            g = torch.Generator().manual_seed(seed)
            q, k, v = (torch.randn(n, D, generator=g, dtype=torch.float64) for n in (SQ, skv, skv))
            ref = forward(q, k, v, sharp, None)
            for mode in readings:
                readings[mode].append(snr(forward(q, k, v, sharp, mode), ref))
            gaps.append(readings["e4m3"][-1] - readings["e5m2"][-1])
            n_p, sig = noise(forward(q, k, v, sharp, "e4m3"), ref)
            n_v, _ = noise(forward(q, k, v, sharp, None, "e4m3"), ref)
            n_both, _ = noise(forward(q, k, v, sharp, "e4m3", "e4m3"), ref)
            additivity.append(n_both / (n_p + n_v))
            p_v_both.append(10 * math.log10(sig / n_both))
        original = skv == 8192 and sharp == 1.0
        for mode, claimed in (("bf16", 57.47), ("e4m3", 33.41), ("e5m2", 27.40)):
            points.append(kb.value(place, readings[mode], what=f"SNR of O, P in {mode}", claimed=claimed, unit="dB",
                                   tolerance_pct=10.0, line=191, original=original))
        points.append(kb.value(place, gaps, what="SNR gap e4m3 P minus e5m2 P", claimed=6.0, unit="dB",
                               tolerance_pct=20.0, line=191, original=original))
        points.append(kb.value(place, additivity, what="noise power (P and V in e4m3) / (P alone + V alone)",
                               claimed=1.0, unit="x", tolerance_pct=10.0, line=191, original=original))
        points.append(kb.value(place, p_v_both, what="SNR of O, P and V both in e4m3", unit="dB", line=191))
    # the page's estimate: a kernel measured at 51.61 dB, its bf16 P replaced by e4m3 P (model 33.41 dB).
    # E20 shifted the model by the kernel's distance to it (33.41 - (57.47 - 51.61) = 27.55); adding powers gives:
    added = -10 * math.log10(10 ** (-51.61 / 10) - 10 ** (-57.47 / 10) + 10 ** (-33.41 / 10))
    points.append(kb.value({"op": "attention_forward_model", "head_dim": D, "from": "E20's own numbers"}, [added],
                           what="fp8-P kernel SNR estimated by adding noise powers", claimed=27.6, unit="dB",
                           tolerance_pct=10.0, line=191))
    return {"points": points, "finding": "SNR of O for P in bf16/e4m3/e5m2 and the additivity of two quantizations"}
