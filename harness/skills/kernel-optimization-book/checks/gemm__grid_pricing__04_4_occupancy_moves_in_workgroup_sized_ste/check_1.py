"""gemm/grid_pricing.md §4 "Occupancy moves in workgroup-sized steps".

line 256: "The register tier gives waves per SIMD (`waves_per_simd` in §1). A workgroup's waves must all be resident
on one CU, so the reachable occupancy is quantized by workgroup size" (unmarked).
line 267 (E39): "At M 256-4096, the two-workgroups-per-CU builds tried on four bf16 GEMMs all lost to the incumbent
kernels, but only N=28672 timed a one-per-CU control on the same tile, and there two per CU won."

Arms (all bf16, out = a @ b^T):
- "128x128 tile, 2 WG/CU": aiter's FlyDSL gfx950 hgemm at 128x128x64, 2 LDS stages, 8 waves, one tile per WG
  (t128_2cu/); its 64 KiB of LDS lets two WGs share a CU.
- "128x128 tile, 1 WG/CU": the same code object launched with 96 KiB of dynamic LDS added to its static 64 KiB
  (t128_1cu/), so one WG per CU.
- line 256's quantization, on LDS instead of registers: the same code with +16 KiB (80 KiB per WG, two still fit
  160 KiB: t128_lds80/) and with +17 KiB (81 KiB, only one fits: t128_lds81/). A resource change that does not
  cross a whole-workgroup step changes nothing; one KiB more that crosses it halves the resident waves.
- "incumbent": the delivered FlyDSL kernel of the shape (256x256 / persistent designs, one WG per CU).
Places: N=28672 K=512 (E39's place), N=7168 K=512, N=6144 K=1536, N=128 K=6144 (the other E39 shapes), and
N=6144 K=16384 (long K loop), at m chosen so the 128x128 tile count falls below 256, between 256 and 512, and far
above 512.
"""
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__grid_pricing__04_4_occupancy_moves_in_workgroup_sized_ste", "page": "gemm/grid_pricing.md",
        "statements": [256, 267]}

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"
INCUMBENT = {
    (28672, 512): IMPLS + "gemm_n28672_k512/1bb4b87c023603b1.json",
    (7168, 512): IMPLS + "gemm_n7168_k512/869d8015b4aaff53.json",
    (6144, 1536): IMPLS + "gemm_n6144_k1536/d98f240e6ff6c6bb.json",
    (128, 6144): IMPLS + "gemm_n128_k6144/c58e9c0252303d4c.json",
    (6144, 16384): IMPLS + "gemm_n6144_k16384/83ba6c53658c6b24.json",
}
PLACES = {
    (28672, 512): [256, 1024, 4096],
    (7168, 512): [2048, 4096],
    (6144, 1536): [512, 1024],
    (128, 6144): [2048],
    (6144, 16384): [1024],
}
TWO, ONE, INC = ("128x128 tile, 2 WG/CU (64 KiB LDS)", "128x128 tile, 1 WG/CU (LDS padded to 160 KiB)",
                 "incumbent delivered kernel")
L80, L81 = "128x128 tile, LDS padded to 80 KiB/WG (2 fit)", "128x128 tile, LDS padded to 81 KiB/WG (1 fits)"
MIN_SNR_DB = 40.0


def run():
    points, notes = [], []
    two = kb.load_dir(os.path.join(HERE, "t128_2cu"))
    one = kb.load_dir(os.path.join(HERE, "t128_1cu"))
    l80 = kb.load_dir(os.path.join(HERE, "t128_lds80"))
    l81 = kb.load_dir(os.path.join(HERE, "t128_lds81"))
    for (n, k), ms in PLACES.items():
        inc = kb.load_impl(INCUMBENT[(n, k)])
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
        for case in task.cases:
            m = int(case.split("=")[1])
            extra = (n, k, m) == (28672, 512, 1024)
            arms = {TWO: two.run, ONE: one.run, INC: inc.run}
            if extra:
                arms[L80] = l80.run
                arms[L81] = l81.run
                arms["control: " + TWO] = two.run
            for label, fn in arms.items():
                acc = kb.accuracy(task, fn, case)["out"]
                notes.append(f"N={n} K={k} m={m} {label}: snr {acc['snr_db']:.1f} dB")
                assert acc["snr_db"] >= MIN_SNR_DB and acc["nonfinite_match"], (case, label, acc)
            t = kb.time_kernels(task, case, arms)
            tiles = -(-m // 128) * -(-n // 128)
            place = {"op": "gemm", "n": n, "k": k, "m": m, "tiles_128x128": tiles, "k_steps": k // 64}
            orig = (n, k) in ((28672, 512), (7168, 512), (6144, 1536), (128, 6144))
            points.append(kb.point(place, t[TWO], t[ONE], labels=(TWO, ONE), claim="a", line=267,
                                   original=(n, k) == (28672, 512)))
            points.append(kb.point(place, t[INC], t[TWO], labels=(INC, TWO), claim="a", line=267, original=orig))
            if extra:
                points.append(kb.point(place, t[TWO], t[L80], labels=(TWO, L80), claim="tie", line=256))
                points.append(kb.point(place, t[L80], t[L81], labels=(L80, L81), claim="a", line=256))
                points.append(kb.point(place, t[L81], t[ONE], labels=(L81, ONE), claim="tie", line=256))
                points.append(kb.point(place, t["control: " + TWO], t[TWO], labels=("control: " + TWO, TWO),
                                       line=267, control=True))
    return {"points": points, "notes": notes,
            "finding": "same 128x128 code object at 2 vs 1 WG/CU (LDS-padded), against each shape's incumbent"}
