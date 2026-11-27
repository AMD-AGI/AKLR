"""moe/grouped_correctness.md §5 "Out-of-bounds reads that only skew exposes".

line 85: "Operand layout decides whether the descriptor can clamp an over-run. With tokens as the inner dimension
(MX wgrad operands [OUT, M_total]) it cannot, and an over-running K step accumulates the next group's real tokens;
the guard is a run-time K check (grouped_variable_k.md §3). Only an unbalanced gate sees it (§1)."  (unmarked)
line 88: "Values that feed a descriptor, the record count as well as the base, must be wave-uniform ... an unpinned
value gave 'a non-deterministic wrong answer rather than a fault' ... gate with SNR on repeated runs." (unmarked)

Turbo's MX wgrad and FlyDSL bf16 kernels are not on this machine, so the relation of line 85 is measured on a
minimal grouped wgrad built here (wgrad_buf.hip: raw buffer descriptors, K step 32 tokens, no per-element mask):
  token-inner [R, M_total], one descriptor over the operand, no K guard
  token-inner, run-time K guard (k < M_g)
  token-outer [M_total, R], descriptor rebased at m_start*R with records max(M_g*R, 0), no K guard
  token-inner, K guard, record count read per lane from memory (not provably wave-uniform: line 88, HIP path)
Readings: SNR (dB) of each group's dW against an fp32 reference of the same bf16 operands, worst group per call,
three calls per process with NaN-filled outputs, plus whether the three calls were bitwise equal.
"""
import os, sys, math
sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import torch

META = {"order": "moe__grouped_correctness__05_5_out_of_bounds_reads_that_only_skew_exp",
        "page": "moe/grouped_correctness.md", "statements": [85, 88]}

G, OUT, IN, KB = 8, 64, 64, 32
ARMS = {0: "token-inner, whole-operand descriptor, no K guard",
        1: "token-inner, run-time K guard",
        2: "token-outer, per-group rebased descriptor, no K guard",
        3: "token-inner, K guard, per-lane (non-uniform) record count"}


def dists():
    g = torch.Generator().manual_seed(7)
    w = 0.2 + 0.8 * torch.rand(G, generator=g)
    mild = (w / w.sum() * 1000).floor().int().tolist()
    return {
        "balanced, multiple of K step (8x128)": [128] * G,
        "balanced, not a multiple (8x100)": [100] * G,
        "mild skew 0.2-1.0": mild,
        "heavy skew (one group 512)": [512] + [73] * 7,
        "empty groups (3 of 8)": [0, 300, 0, 211, 97, 0, 160, 256],
    }


def snr_db(ref, out):
    err = (out - ref).double().pow(2).sum().item()
    sig = ref.double().pow(2).sum().item()
    if not math.isfinite(err):
        return -999.0
    if sig == 0:
        return 200.0 if err == 0 else -999.0
    return 200.0 if err == 0 else 10 * math.log10(sig / err)


def run():
    import wgrad_buf
    mod = wgrad_buf.module()
    points = []
    for name, lens in dists().items():
        Mt = sum(lens)
        offs = torch.tensor([0] + list(torch.tensor(lens).cumsum(0).tolist()), dtype=torch.int32, device="cuda")
        torch.manual_seed(0)
        Ai = torch.randn(OUT, Mt, device="cuda").bfloat16()          # token-inner
        Bi = torch.randn(IN, Mt, device="cuda").bfloat16()
        Ao, Bo = Ai.t().contiguous(), Bi.t().contiguous()             # token-outer, same values
        ref = torch.stack([Ai[:, s:e].float() @ Bi[:, s:e].float().t()
                           for s, e in zip(offs[:-1].tolist(), offs[1:].tolist())])
        nrec = torch.full((256,), Mt, dtype=torch.int32, device="cuda")
        aligned = all(l % KB == 0 for l in lens)
        for mode, arm in ARMS.items():
            A, B = (Ao, Bo) if mode == 2 else (Ai, Bi)
            worst, outs = [], []
            for _ in range(3):
                C = mod.run(A, B, offs, nrec, OUT, IN, Mt, mode)
                torch.cuda.synchronize()
                outs.append(C.clone())
                worst.append(min(snr_db(ref[g], C[g]) for g in range(G)))
            same = all(torch.equal(outs[0], o) for o in outs[1:])
            place = {"op": "grouped_gemm_wgrad", "arm": arm, "distribution": name, "groups_tile_aligned": aligned,
                     "G": G, "out": OUT, "in": IN, "k_step": KB}
            points.append(kb.value(place, worst, what="worst group SNR", unit="dB",
                                   line=88 if mode == 3 else 85, bitwise_repeat=same, original=False))
            print(name, "|", arm, "|", [round(x, 1) for x in worst], "repeat", same, flush=True)
    return {"points": points,
            "finding": "token-inner without a K guard is exact only when every group is a multiple of the K step; "
                       "the guard or the token-outer rebased descriptor are exact everywhere; a per-lane record count "
                       "on the HIP/LLVM path is exact and deterministic"}


if __name__ == "__main__":
    run()
