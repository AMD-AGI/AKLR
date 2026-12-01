"""flydsl/kernels/flydsl_authoring_method.md, Tier 1, line 76 (E2):
"Loop restructuring — converting constexpr unrolling to `scf.for` is not a reliable speedup, even under code bloat or
register pressure; time both. On a FlyDSL MFMA K loop, 45–78 KB unrolled bodies ran within 2% of a constant-bound
`scf.for` [...] Keep small fixed loops unrolled: with Python-int bounds and a small trip count LLVM unrolls the
`scf.for` back to the same ISA."

E2's kernel (an LDS-free MFMA K loop with 16-byte global loads) is in no repository here. The relation is measured on
the bf16 GEMM p3A of /shared/ab_kernels (N 3072, LDS rings, 256x192 / 256x256 tiles, A in a 3-stage ring) whose
builder has the knob UNR: UNR=1 is the A3 K loop unrolled with range_constexpr, UNR=0 the same steps in a
constant-bound `range(..., init=)` scf.for of two K blocks an iteration. Both arms drop DMA_SPLIT and ZACC (the
scf.for path does not implement them), so they differ in the loop form alone. Axes: m (tile rounds over 256 CUs:
4096 -> 256 tiles, 16384 -> 768), K (K steps of 64: 4, 16, 64 -> unrolled body 1.2k, 3.3k, 11.5k instructions).
Compiled ISA (FLYDSL_DEBUG_DUMP_ASM): K 256 both arms branch-free with 384 MFMAs (the scf.for is unrolled back);
K 1024/4096 the scf.for keeps one loop (384 VGPRs vs 408 unrolled at m 4096; 460 vs 424 at m 16384).
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb

META = {"order": "flydsl__kernels__flydsl_authoring_method__05_tier_1_structural_highest_impact_highest",
        "page": "flydsl/kernels/flydsl_authoring_method.md", "statements": [76]}

GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
HERE = os.path.dirname(os.path.abspath(__file__))
UNR = "unrolled K loop (range_constexpr), 3-stage A ring"
SCF = "constant-bound scf.for K loop, 2 blocks/iter, 3-stage A ring"
PLACES = {1024: [4096, 8192, 16384], 256: [4096], 2048: [4096], 4096: [4096, 16384], 8192: [4096]}


def run():
    unr = kb.load_dir(os.path.join(HERE, "p3a_unrolled"))
    scf = kb.load_dir(os.path.join(HERE, "p3a_scffor"))
    points, acc = [], []
    for k, ms in PLACES.items():
        task = kb.Task(kb.schema_text(GEMM, axes={"n": 3072, "k": k}, workloads=[{"m": m} for m in ms]))
        for case in task.cases:
            m = int(case.split("=")[1])
            snr = {}
            for label, kern in (("unr", unr), ("scf", scf)):
                snr[label] = kb.accuracy(task, kern.run, case)["out"]["snr_db"]
            # bound: both arms at least 80 dB against the baseline (the delivered p3A reads 87-94 dB)
            assert min(snr.values()) > 80, (case, k, snr)
            acc.append(f"k={k} m={m} snr unr {snr['unr']:.1f} scf {snr['scf']:.1f}")
            control = (k == 1024 and m == 4096)
            arms = {"unr": unr.run, "scf": scf.run}
            if control:
                arms["unr2"] = unr.run
            t = kb.time_kernels(task, case, arms)
            place = {"op": "gemm", "n": 3072, "k": k, "m": m, "k_steps": k // 64}
            points.append(kb.point(place, t["scf"], t["unr"], labels=(SCF, UNR), claim="tie", line=76))
            if control:
                points.append(kb.point(place, t["unr2"], t["unr"], labels=(UNR, UNR), control=True, line=76))
    return {"points": points, "accuracy": acc,
            "finding": "scf.for vs unrolled range_constexpr K loop of the p3A bf16 GEMM at N 3072, K 256-4096, m 4096-16384"}
