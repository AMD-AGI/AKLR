"""moe/grouped_variable_k.md, section 7 "Two K-loop bodies: choose by per-group M, not by M_total".

line 138 (E11): "Tensorwise wgrad with a masked chunked body and an exact-trip body (2-stage prefetch, runs exactly
`M_g`): at `M_g = 512` the exact body was 60% faster (856 -> 1369 TF/s); it won by 3-20% at `M_g <= 1024`, the two
were within +-4% between 1024 and 2048, and masked won by 5-15% at `M_g >= 2048`."
line 141 (E12): "Gate on `M_total / G`. A gate on `M_total` sent G=8, `M_g`=512 (`M_total` 4096) to the masked body,
where the exact body was 13% faster."

The Turbo grouped fp8 tensorwise wgrad of E11/E12 is not on this machine. The relation is measured on a stand-in,
wgrad_bodies.py beside this file: one Triton grouped variable-K fp8 wgrad at three tile configurations (A, B, C below), whose only difference between arms is the K-loop body (masked chunked vs exact trip + masked tail).
"""
import os
import sys
sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
from wgrad_bodies import Wgrad

META = {"order": "moe__grouped_variable_k__07_7_two_k_loop_bodies_choose_by_per_group_",
        "page": "moe/grouped_variable_k.md", "statements": [138, 141]}

GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"

# (G, M_g list, N, K, line, claim for arm a = exact-trip)
PLACES = [
    (8, [512] * 8, 2048, 2048, 141, "a"),            # E12's place: G=8, M_g=512, M_total=4096
    (8, [256] * 8, 2048, 2048, 138, "a"),
    (8, [1024] * 8, 2048, 2048, 138, "a"),
    (8, [2048] * 8, 2048, 2048, 138, "b"),
    (8, [4096] * 8, 2048, 2048, 138, "b"),
    (2, [2048] * 2, 2048, 2048, 141, "b"),           # same M_total 4096 as E12's place, M_g 2048
    (32, [128] * 32, 2048, 2048, 141, "a"),          # same M_total 4096, M_g 128
    (8, [500, 523, 1000, 37, 777, 260, 611, 388], 2048, 2048, 138, "a"),   # ragged, tails run
    (8, [512] * 8, 1024, 1024, 138, "a"),            # 64 tiles a group: 512 workgroups
    (8, [4096] * 8, 1024, 1024, 138, "b"),
]
A = (128, 128, 64, 8, 2)   # (BN, BK, BM rows per K chunk, warps, stages)
PLACES = [p + (A,) for p in PLACES]
B = (128, 128, 64, 4, 3)   # the fastest of six tiles tried (526-642 TF/s)
C = (256, 256, 64, 8, 2)   # a 256x256 tile in 8 warps: register-bound
PLACES += [
    (8, [512] * 8, 2048, 2048, 141, "a", B),
    (8, [4096] * 8, 2048, 2048, 138, "b", B),
    (2, [2048] * 2, 2048, 2048, 141, "b", B),
    (32, [128] * 32, 2048, 2048, 141, "a", B),
    (8, [512] * 8, 2048, 2048, 141, "a", C),
    (8, [4096] * 8, 2048, 2048, 138, "b", C),
]


def run():
    task = kb.Task(kb.schema_text(GEMM, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    points, snrs = [], []
    for i, (g, sizes, n, k, line, claim, cfg) in enumerate(PLACES):
        kw = dict(zip(("bn", "bk", "bm", "warps", "stages"), cfg))
        exact, masked = Wgrad(sizes, n, k, True, **kw), Wgrad(sizes, n, k, False, **kw)
        s_e, s_m = exact.snr_db(), masked.snr_db()
        snrs.append((s_e, s_m))
        assert s_e > 40 and s_m > 40, (sizes, s_e, s_m)   # fp8 inputs, bf16 out: ~55 dB against fp32 torch
        arms = {"exact": exact, "masked": masked}
        if i == 0:
            arms["exact_again"] = exact
        t = kb.time_arms(task, arms, rounds=16)
        mg = sum(sizes) / g
        place = {"op": "grouped_wgrad_fp8_tensorwise", "G": g, "M_g": mg, "M_total": sum(sizes), "N": n, "K": k,
                 "ragged": len(set(sizes)) > 1, "stand_in": "triton %dx%d tile, %d-row K chunk, %d warps, %d stages" % cfg}
        points.append(kb.point(place, t["exact"], t["masked"], labels=("exact-trip K body", "masked chunked K body"),
                               claim=claim, original=(i == 0), line=line))
        if i == 0:
            points.append(kb.point(place, t["exact"], t["exact_again"], labels=("exact-trip K body", "exact-trip K body"),
                                   control=True, line=line))
        flops = 2.0 * sum(sizes) * n * k
        for label in ("exact", "masked"):
            med = sorted(t[label])[len(t[label]) // 2]
            print(f"G={g} M_g={mg:g} N={n} {label}: {med:.1f} us {flops / med / 1e6:.0f} TF/s", flush=True)
    return {"points": points, "snr_db": snrs,
            "finding": "exact-trip vs masked chunked K body on a Triton fp8 grouped wgrad stand-in, M_g 128-4096"}
