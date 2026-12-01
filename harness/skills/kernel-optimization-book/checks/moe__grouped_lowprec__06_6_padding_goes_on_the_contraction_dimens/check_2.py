"""moe/grouped_lowprec.md §6 "Padding goes on the contraction dimension", lines 141-143 (E18):
"A row pitch ≡ 64 mod 128 B makes every other row straddle two lines ... The same pad (to 128) for a fused SwiGLU
MLP whose hidden and expert widths are both ≡ 64 mod 128: forward 8.2% and backward 2.6% less time."

The fused SwiGLU training MLP of E18 (gpt-oss-20b, H=I=2880, G=32, Turbo/FlyDSL fwd+bwd) is in no repository here.
The relation it rests on is general: the same GEMM on K = 2880 (a bf16 row pitch of 5760 B, ≡ 64 mod 128) against
the same operands zero-padded to K = 2944 (pitch 5888 B ≡ 0 mod 128). Measured on aiter's tuned bf16 GEMM
(gemm_a16w16, the GEMM op's baseline) at the two projections of the gpt-oss MLP (gate-up N=5760, down N=2880,
K=2880) over tokens per expert, and at one large-K place (N=1024, K=7232 -> 7296). The padded copies are made once,
outside the timed call (the weights and activations are stored padded, as the page prescribes: never re-pad per
call). Arm a = padded; the claim is that it takes less time for the same real work.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_lowprec__06_6_padding_goes_on_the_contraction_dimens",
        "page": "moe/grouped_lowprec.md", "statements": [143]}

GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
# (n, k_real, k_padded, ms)
PLACES = [
    (5760, 2880, 2944, [128, 1024, 2048]),  # gpt-oss gate-up projection: between the places of check_1
    (2880, 2880, 2944, [1024, 2048]),       # gpt-oss down projection
    (1024, 7232, 7296, [512]),             # large K
]


def run():
    import torch
    from aiter.tuned_gemm import gemm_a16w16

    points = []
    notes = []
    for n, k, kp, ms in PLACES:
        task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": kp}, workloads=[{"m": m} for m in ms]))
        for case in task.cases:
            m = int(kb._case_axes(case)["m"])
            call = task.api_call(case)
            a_p, b_p = call["a"], call["b"]
            # zero the pad so the padded call computes the real product
            a_p[:, k:] = 0
            b_p[:, k:] = 0
            a = a_p[:, :k].contiguous()
            b = b_p[:, :k].contiguous()
            assert a.stride(0) == k and a_p.stride(0) == kp
            ref = gemm_a16w16(a_p, b_p).float()
            got = gemm_a16w16(a, b).float()
            err = (got - ref).abs().max().item()
            snr = (10 * torch.log10(ref.pow(2).sum() / (got - ref).pow(2).sum().clamp_min(1e-30))).item()
            notes.append(f"n={n} k={k} m={m}: unpadded vs padded max|d|={err:.3g} snr={snr:.1f} dB")
            assert snr > 40, notes[-1]
            arms = {
                "padded K to 128": lambda: gemm_a16w16(a_p, b_p),
                "unpadded K≡64 mod 128": lambda: gemm_a16w16(a, b),
            }
            control = n == 2880 and m == 1024
            if control:
                arms["unpadded K≡64 mod 128 (again)"] = lambda: gemm_a16w16(a, b)
            times = kb.time_arms(task, arms, rounds=16)
            times = {key: kb._at_case(v, case) for key, v in times.items()}
            place = {"op": "gemm", "n": n, "k": k, "k_padded": kp, "m": m, "kernel": "aiter gemm_a16w16 bf16"}
            points.append(kb.point(place, times["padded K to 128"], times["unpadded K≡64 mod 128"],
                                   labels=("padded K to 128", "unpadded K≡64 mod 128"), claim="a",
                                   original=False, line=143))
            if control:
                points.append(kb.point(dict(place, control="same arm twice"), times["unpadded K≡64 mod 128"],
                                       times["unpadded K≡64 mod 128 (again)"],
                                       labels=("unpadded", "unpadded again"), control=True, line=143))
    return {"points": points, "notes": notes,
            "finding": "padded-K (multiple of 128) vs K≡64 mod 128 on aiter's bf16 GEMM at gpt-oss MLP shapes"}
