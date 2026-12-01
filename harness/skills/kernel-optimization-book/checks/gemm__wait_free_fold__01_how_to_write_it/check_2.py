"""gemm/wait_free_fold.md, § How to write it, line 67 (evidence E13):
"Or, with two splits, exchange instead of count (bf16 GEMM N=256, K=6144, m=512). ... Its first version, one word
per tile swapped by the workgroup and no sentinel, read 7.95-7.97 µs against 8.36-8.39 for the compare-and-swap
chain it replaced at m=512; ..."

Arms: "exchange per wave" = delivered N=256 K=6144 e144986609f2bd34 (split 2 at m=512: each wave's lane 0 swaps the
tag into its own word, sentinel written back); "CAS chain per tile" = the same source with the split-2 arrival
replaced by the kernel's own split-4 path (s_waitcnt + barrier, thread 0 runs the tagged compare-and-swap chain on one
word per tile, the folder resets it by compare-and-swap, flag through LDS). Other places: the same pair forced to the
m-512 bucket's 32x32 tiles at split 2 at every m (n256_s2_*: m 256, 1024, 4096, i.e. 128, 512 and 2048 workgroups
against 256 CUs), and the m-1024 bucket's 64x64 tiles forced to split 2 (n256_ks2_*) at m 2048.
Bound held: SNR against the baseline >= 40 dB (the delivered kernel reads 47-51 dB at these cases).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__wait_free_fold__01_how_to_write_it", "page": "gemm/wait_free_fold.md", "statements": [67]}
HERE = Path(__file__).resolve().parent
T = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
IMPL = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n256_k6144/e144986609f2bd34.json"
X, C = "exchange per wave, split 2", "CAS chain per tile, split 2"


def run():
    points, notes = [], []
    task = kb.Task(kb.schema_text(T, axes={"n": 256, "k": 6144}, workloads=[{"m": m} for m in (256, 512, 1024, 2048, 4096)]))
    pairs = {"m=512": (kb.load_impl(IMPL), kb.load_dir(HERE / "n256_cas"), "32x32 tiles, 128 tiles, 256 workgroups"),
             "m=2048": (kb.load_dir(HERE / "n256_ks2_xchg"), kb.load_dir(HERE / "n256_ks2_cas"), "64x64 tiles, 128 tiles, 256 workgroups")}
    s2 = (kb.load_dir(HERE / "n256_s2_xchg"), kb.load_dir(HERE / "n256_s2_cas"))
    pairs["m=256"] = (*s2, "32x32 tiles, 64 tiles, 128 workgroups")
    pairs["m=1024"] = (*s2, "32x32 tiles, 256 tiles, 512 workgroups")
    pairs["m=4096"] = (*s2, "32x32 tiles, 1024 tiles, 2048 workgroups")
    for case in task.cases:
        xk, ck, tiles = pairs[case]
        arms = {X: xk.run, C: ck.run}
        if case == "m=512":
            arms[X + " (copy)"] = kb.load_impl(IMPL).run
        bad = False
        for label, fn in arms.items():
            try:
                r = kb.accuracy(task, fn, case)["out"]
            except AssertionError as error:
                r = {"error": repr(error)}
            notes.append(f"{case} {label}: snr {r.get('snr_db')}")
            bad |= not (r.get("snr_db", -1) >= 40 and r.get("nonfinite_match", False))
        if bad:
            continue
        times = kb.time_kernels(task, case, arms)
        m = int(case.split("=")[1])
        place = {"op": "gemm", "n": 256, "k": 6144, "m": m, "split": 2, "tiles": tiles}
        points.append(kb.point(place, times[X], times[C], labels=(X, C), claim="a", original=m == 512, line=67))
        if X + " (copy)" in times:
            points.append(kb.point(place, times[X], times[X + " (copy)"], labels=(X, X + " (copy)"),
                                   control=True, line=67))
    return {"points": points, "finding": "split-2 arrival: one exchange per wave vs a tagged CAS chain per tile",
            "notes": notes}
