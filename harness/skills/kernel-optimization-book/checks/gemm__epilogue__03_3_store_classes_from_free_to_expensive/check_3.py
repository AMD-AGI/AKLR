"""gemm/epilogue.md section 3, lines 161-162:
"Never store the high half of an f32 accumulator as bf16. That is truncation, not round-to-nearest-even."
"(field, E19) It cost 5.8 dB SNR."  E19: Turbo MXFP4 dense GEMM, BLOCK_N=192, `buffer_store_short_d16_hi` of the
accumulator: SNR 55.6 -> 49.77 dB.

The Turbo MXFP4 kernel is not on this machine. The relation is a general one: the same f32 GEMM accumulators stored
as bf16 by keeping the high 16 bits (truncation toward zero) or by round-to-nearest-even (`v_cvt_pk_bf16_f32`,
torch's .to(bfloat16)). Measured here on f32 accumulators of bf16 GEMMs (CPU, fp32 accumulate, so no GPU time is
taken), SNR against an fp64 reference, at several K and input distributions, 3 seeds each. The number is the SNR
loss in dB (RNE SNR minus truncation SNR). Theory for a uniform mantissa: error power 1/3 ulp^2 against 1/12, 6.02 dB.
"""
import sys; sys.path.insert(0, "/exp")
import math
import kbcheck as kb
import torch

META = {"order": "gemm__epilogue__03_3_store_classes_from_free_to_expensive", "page": "gemm/epilogue.md",
        "statements": [161, 162]}


def snr_db(ref, out):
    err = (out.double() - ref).pow(2).sum()
    return 10 * math.log10(ref.pow(2).sum().item() / max(err.item(), 1e-300))


def truncate_bf16(x32):
    bits = x32.contiguous().view(torch.int32) & torch.tensor(-65536, dtype=torch.int32)
    return bits.view(torch.float32)


def run():
    points = []
    for dist in ("normal", "uniform_pos"):
        for k in (128, 1536, 7168):
            losses = []
            for seed in range(3):
                g = torch.Generator().manual_seed(seed)
                m, n = 256, 512
                if dist == "normal":
                    a = torch.randn(m, k, generator=g); b = torch.randn(n, k, generator=g)
                else:
                    a = torch.rand(m, k, generator=g); b = torch.rand(n, k, generator=g)
                a = a.to(torch.bfloat16); b = b.to(torch.bfloat16)
                ref = a.double() @ b.double().T
                acc = a.float() @ b.float().T          # the f32 accumulator
                rne = acc.to(torch.bfloat16).float()
                trunc = truncate_bf16(acc)
                losses.append(snr_db(ref, rne) - snr_db(ref, trunc))
            points.append(kb.value({"op": "gemm", "dtype": "bf16 out from f32 acc", "k": k, "inputs": dist,
                                    "m": 256, "n": 512},
                                   losses, what="SNR loss of truncation vs RNE", claimed=5.8, unit="dB",
                                   tolerance_pct=10.0, line=162))
    return {"points": points, "finding": "truncating f32 accumulators to bf16 loses about 6 dB SNR against RNE"}


if __name__ == "__main__":
    for p in run()["points"]:
        print(p["place"], p["measured"])
