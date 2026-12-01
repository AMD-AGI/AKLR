"""moe/grouped_variable_k.md, section 3, line 77 (unmarked, no evidence):
"Token-inner operands (MX, [OUT, M_total]). A record count bounds the whole row band, not a row's token range, so a
tile that runs past its group reads the next group's real tokens and accumulates them. Pad each group to the K block
(128 tokens in MX8) so the step count is exact (MX8:1481), and guard the last chunk at run time (k_abs < k_iters).
Only an unbalanced gate sees a missing guard: tile-aligned groups never over-run (grouped_correctness.md section 1)."

The MX8 kernel (Primus-Turbo) is not on this machine; the relation is a general one, measured here on a minimal bf16
Triton variable-K wgrad with token-inner operands (wgrad_token_inner.py beside this file): SNR against an fp32
reference for three tails (no guard: loads bounded by the row band only; run-time guard to the group end; groups
zero-padded to the K block, no guard) over group-length distributions, and the guard's time cost.
"""
import sys; sys.path.insert(0, "/exp")
import math
import os
import random
import kbcheck as kb
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wgrad_token_inner as w

META = {"order": "moe__grouped_variable_k__03_3_k_tails_let_the_descriptor_zero_them_e",
        "page": "moe/grouped_variable_k.md", "statements": [77]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"  # its Task gives the clock only
OUT_M, OUT_N, G = 1024, 1024, 8


def sizes_for(dist, total, BK):
    rng = random.Random(dist)
    if dist == "balanced_aligned":       # every group a multiple of BK
        return [total // G] * G
    if dist == "balanced_unaligned":     # equal groups, length not a multiple of BK
        return [total // G + 3] * G
    if dist == "skewed_aligned":         # unbalanced, every group a multiple of BK
        w_ = [rng.uniform(0.2, 1.0) for _ in range(G)]
        return [max(1, round(total * x / sum(w_) / BK)) * BK for x in w_]
    if dist == "skewed_random":          # Turbo-style mild skew, random lengths
        w_ = [rng.uniform(0.2, 1.0) for _ in range(G)]
        return [max(1, round(total * x / sum(w_))) for x in w_]
    if dist == "one_hot_empty":          # one group with ~all tokens, two empty
        return [total - 6 * 37 - 1] + [37] * 6 + [0]
    if dist == "aligned_64_not_128":     # equal groups, multiples of 64 but not of the kernel's K block 128
        return [total // G + 64] * G
    if dist == "heavy_half":             # one group with half the tokens
        rest = total // 2
        return [total - rest] + [rest // (G - 1) + (1 if i < rest % (G - 1) else 0) for i in range(G - 1)]
    raise ValueError(dist)


def snr_db(ref, out):
    ref = ref.double(); out = out.double()
    noise = (out - ref).pow(2).sum().item()
    return 200.0 if noise == 0 else 10 * math.log10(ref.pow(2).sum().item() / noise)


def run():
    points = []
    torch.manual_seed(0)
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    for dist, BK in (("balanced_aligned", 64), ("balanced_unaligned", 64), ("skewed_aligned", 64),
                     ("skewed_random", 64), ("one_hot_empty", 64), ("heavy_half", 64),
                     ("aligned_64_not_128", 128), ("aligned_64_not_128", 64)):
        sizes = sizes_for(dist, 8192, BK)
        total = sum(sizes)
        a = torch.randn(OUT_M, total, dtype=torch.bfloat16, device="cuda")
        b = torch.randn(OUT_N, total, dtype=torch.bfloat16, device="cuda")
        offs = torch.tensor([0] + torch.tensor(sizes).cumsum(0).tolist(), dtype=torch.int32, device="cuda")
        ref = torch.zeros(G, OUT_M, OUT_N, dtype=torch.float32, device="cuda")
        s0 = 0
        for g, s in enumerate(sizes):
            ref[g] = a[:, s0:s0 + s].float() @ b[:, s0:s0 + s].float().T
            s0 += s
        aligned = all(s % BK == 0 for s in sizes)
        place = {"op": "grouped_gemm_wgrad_token_inner", "dist": dist, "G": G, "M_total": total,
                 "out_m": OUT_M, "out_n": OUT_N, "BK": BK, "groups_multiple_of_BK": aligned}
        ap, bp, offp = w.pad_groups(a, b, sizes, BK)
        for arm, call in (("no guard (row-band bound)", lambda o: w.wgrad(a, b, offs, o, False, BK=BK)),
                          ("run-time guard to group end", lambda o: w.wgrad(a, b, offs, o, True, BK=BK)),
                          ("groups padded to BK, no guard", lambda o: w.wgrad(ap, bp, offp, o, False, BK=BK))):
            readings = []
            for _ in range(2):  # two calls, NaN-filled output between them
                out = torch.full((G, OUT_M, OUT_N), float("nan"), dtype=torch.float32, device="cuda")
                call(out)
                torch.cuda.synchronize()
                readings.append(snr_db(ref, out))
            # the statement: only the unguarded arm on unaligned groups over-runs (low SNR); fp32 accumulate of
            # bf16 products against an fp32 reference of the same products reads > 100 dB when correct
            expect_wrong = arm.startswith("no guard") and not aligned
            points.append(kb.value({**place, "arm": arm}, readings, what=f"SNR of {arm}", unit="dB", line=77,
                                   expect="wrong (< 40 dB)" if expect_wrong else "correct (> 100 dB)",
                                   holds=(min(readings) < 40) if expect_wrong else (min(readings) > 100)))
        if dist in ("balanced_aligned", "skewed_random"):
            o1 = torch.empty(G, OUT_M, OUT_N, dtype=torch.float32, device="cuda")
            o2 = torch.empty_like(o1)
            arms = {"no guard": lambda: w.wgrad(a, b, offs, o1, False, BK=BK),
                    "guard": lambda: w.wgrad(a, b, offs, o1, True, BK=BK),
                    "guard (2nd label)": lambda: w.wgrad(a, b, offs, o2, True, BK=BK)}
            t = kb.time_arms(task, arms)
            points.append(kb.point(place, t["guard"], t["no guard"],
                                   labels=("run-time guard to group end", "no guard (row-band bound)"),
                                   line=77, claim=None))
            points.append(kb.point(place, t["guard"], t["guard (2nd label)"],
                                   labels=("run-time guard", "run-time guard (2nd label)"), line=77, control=True))
    return {"points": points,
            "finding": "token-inner variable-K wgrad: without a run-time guard a tile over-runs into the next group "
                       "exactly when a group length is not a multiple of the K block; aligned groups (balanced or "
                       "skewed) and padded groups are exact."}
