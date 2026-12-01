"""moe/grouped_scheduling.md §4 "Band width (GROUP_M) against K", line 183 (no evidence id; cites Turbo MX4 sources).

line 183: "On MXFP4, keeping B resident with a 2D band lost to a 1D band that sweeps all of N for each row pair. Turbo
records a 6-wide group_n band losing on all four NT cells; on wgrad the 1D band was 3.7% faster, with an L2 hit rate of
62.7% instead of 57.9% and 2.49 GB of HBM reads instead of 2.86, at identical request and MFMA counts."

Turbo's MXFP4 kernels are not on this machine, and the container has no working PMC counter path (L2 hit rate / HBM
bytes are not read here). The relation (1D band: a row pair, GROUP_M 2, sweeping all N, against a 2D band: a 6-wide
group_n column band sweeping all M blocks of the group with B resident) is measured on the minimal bf16 Triton grouped
M-split GEMM of bandgemm.py / band2d.py (128x128x64 tiles, 16 groups x 2048 tokens, contiguous-slice XCD placement),
NT and NN. GROUP_M 8 (1D) is timed beside them as the best 1D band of check_1.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_scheduling__04_4_band_width_group_m_against_k",
        "page": "moe/grouped_scheduling.md", "statements": [183]}
HERE = Path(__file__).resolve().parent
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
PLACES = [(2944, 5760, "nt"), (11520, 2944, "nt"), (2944, 5760, "nn")]
ONE_D = "1D band: GROUP_M 2 row pair sweeping all N"
ONE_D8 = "1D band: GROUP_M 8 sweeping all N"
TWO_D = "2D band: 6-wide group_n column band sweeping all 16 M blocks of the group"


def run():
    sys.path.insert(0, str(HERE))
    import torch
    import bandgemm as bg
    import band2d
    task = kb.Task(kb.schema_text(CLOCK, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    points, notes = [], []
    for K, N, layout in PLACES:
        prob = bg.Problem([2048] * 16, N, K, layout=layout, seed=K + N)
        calls = {ONE_D: band2d.arm(prob, 2, N // 128), ONE_D8: band2d.arm(prob, 8, N // 128),
                 TWO_D: band2d.arm(prob, 16, 6)}
        control = (K, N, layout) == (2944, 5760, "nt")
        if control:
            calls["control copy of " + ONE_D] = band2d.arm(prob, 2, N // 128)
        ref = calls[ONE_D]().clone()
        snr = bg.snr_db(prob, ref)
        assert snr > 40, (K, N, layout, snr)
        for k, c in calls.items():
            assert torch.equal(c(), ref), k
        times = kb.time_arms(task, calls)
        place = {"op": "grouped_gemm_msplit_bf16", "groups": 16, "tokens_per_group": 2048, "n": N, "k": K,
                 "layout": layout, "xcd_placement": "slices", "tile": "128x128x64"}
        points.append(kb.point({**place, "band": "1D GROUP_M 2 vs 2D group_n 6"}, times[ONE_D], times[TWO_D],
                               labels=(ONE_D, TWO_D), claim="a", line=183))
        points.append(kb.point({**place, "band": "1D GROUP_M 8 vs 2D group_n 6"}, times[ONE_D8], times[TWO_D],
                               labels=(ONE_D8, TWO_D), claim="a", line=183))
        if control:
            points.append(kb.point({**place, "band": "1D GROUP_M 2 vs itself"}, times[ONE_D],
                                   times["control copy of " + ONE_D], labels=(ONE_D, "control copy"),
                                   control=True, line=183))
        med = {k: sorted(v)[len(v) // 2] for k, v in times.items()}
        notes.append(f"K={K} N={N} {layout}: snr {snr:.1f} dB, bit-identical; medians us " +
                     "; ".join(f"{k}={v:.0f}" for k, v in med.items()))
    return {"points": points, "notes": notes,
            "finding": "1D band (row pair / GROUP_M 8 sweeping N) against a 6-wide 2D group_n band, per K / N / layout"}


if __name__ == "__main__":
    out = run()
    for p in out["points"]:
        pl = p["place"]
        print(pl["k"], pl["n"], pl["layout"], pl["band"], f"{p['gap_pct']:+.2f}%", p["winner"], p["claim"])
    print("\n".join(out["notes"]))
