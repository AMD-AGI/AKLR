"""gemm/small_m.md § 4. Split-K, lines 151 and 196.

151: "When it pays: a single N-block (narrow N), where split-K is the only parallelism (34.1 -> 5.0 us at 1x32x6144
with split-K 12 (E31)), and latency-bound rows. When it does not: streaming rows that already have ~100+ N-blocks,
short K (splitting K=512 to fill a 0.44-wave grid cost 15-18% (E32)) ..."
196: "Split-K in one launch on launch-tagged slots paid at m=64 and 128 on N=128, K=6144 and at m=16 on N=2048,
K=7168, read 0.5-1.1% slower at m=32 on N=128 and lost at m=1 and 8 on N=2048 (E113, E114)."

Two arm families, each with split-K as the only change:
- aiter's FlyDSL A16W16 'ft' kernel at a 16x32x64 tile (1x2 waves): split_k 1 against split_k s (aiter's protocol:
  ticket, first split zeroes C, the others wait, bf16 atomic adds). Places of line 151.
- the delivered N 2048, K 7168 small-M kernel's two builders (the E114 kernel): whole K per workgroup (waves split K)
  against split-K 4 on launch-tagged slots folded in order. Places of line 196, and of line 151 at many N-blocks.
"""
import os
import sys

sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import arms

META = {"order": "gemm__small_m__04_4_split_k", "page": "gemm/small_m.md", "statements": [151, 196]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
MIN_SNR_DB = 40.0  # bf16 output: split-K partials read 45-48 dB against the baseline, split-K 1 reads inf

# (line, n, k, m, label_a, arm_a, label_b, arm_b, claim, original, extra place keys)
FT = (16, 32, 64)


def ft(s):
    return arms.hgemm(*FT, s, 1, 2)


def places():
    return [
        # line 151: single N-block, split-K the only parallelism (E31's place)
        (151, 32, 6144, 1, "aiter ft 16x32, split-K 12", ft(12), "aiter ft 16x32, no K split", ft(1), "a", True,
         {"n_blocks": 1, "split_k": 12}),
        (151, 32, 6144, 1, "aiter ft 16x32, split-K 8", ft(8), "aiter ft 16x32, no K split", ft(1), "a", False,
         {"n_blocks": 1, "split_k": 8}),
        # line 151: short K, a 0.44-wave grid (112 tiles of 256 CUs), split 2 to fill it (E32's relation)
        (151, 3584, 512, 8, "aiter ft 16x32, split-K 2", ft(2), "aiter ft 16x32, no K split", ft(1), "b", False,
         {"n_blocks": 112, "split_k": 2}),
        # line 151: ~100+ N-blocks, long K
        (151, 4096, 7168, 1, "aiter ft 16x32, split-K 2", ft(2), "aiter ft 16x32, no K split", ft(1), "b", False,
         {"n_blocks": 128, "split_k": 2}),
        (151, 16384, 2048, 1, "aiter ft 16x32, split-K 2", ft(2), "aiter ft 16x32, no K split", ft(1), "b", False,
         {"n_blocks": 512, "split_k": 2}),
        # line 196: E114's place, delivered kernel's builders
        (196, 2048, 7168, 1, "tagged split-K 4 (1,16,32,4,6)", arms.skw_split(2048, 7168, 1, 1, 16, 32, 4, 6),
         "whole K, 4 waves split K (4,16,10)", arms.skw_wholek(2048, 7168, 1, 4, 16, 10), "b", True,
         {"split_k": 4}),
        (196, 2048, 7168, 8, "tagged split-K 4 (1,16,32,4,6)", arms.skw_split(2048, 7168, 8, 1, 16, 32, 4, 6),
         "whole K, 4 waves split K (4,16,10)", arms.skw_wholek(2048, 7168, 8, 4, 16, 10), "b", True,
         {"split_k": 4}),
        (196, 2048, 7168, 16, "tagged split-K 4 (1,16,32,4,6)", arms.skw_split(2048, 7168, 16, 1, 16, 32, 4, 6),
         "whole K, 4 waves split K (4,16,10)", arms.skw_wholek(2048, 7168, 16, 4, 16, 10), "a", True,
         {"split_k": 4}),
        # line 196: E113's shape (another kernel than E113's: same two builders), m 32 and 64
        (196, 128, 6144, 32, "tagged split-K 4 (1,32,16,4,6)", arms.skw_split(128, 6144, 32, 1, 32, 16, 4, 6),
         "whole K, 4 waves split K (4,32,8)", arms.skw_wholek(128, 6144, 32, 4, 32, 8), "b", False,
         {"split_k": 4}),
        (196, 128, 6144, 64, "tagged split-K 4 (2,64,16,4,3)", arms.skw_split(128, 6144, 64, 2, 64, 16, 4, 3),
         "whole K, 4 waves split K (4,64,4)", arms.skw_wholek(128, 6144, 64, 4, 64, 4), "a", False,
         {"split_k": 4}),
        # line 151/196 at many N-blocks: N 16384, K 2048, m 16 (2048 whole-K workgroups)
        (151, 16384, 2048, 16, "tagged split-K 4 (1,16,32,4,6)", arms.skw_split(16384, 2048, 16, 1, 16, 32, 4, 6),
         "whole K, 4 waves split K (4,16,8)", arms.skw_wholek(16384, 2048, 16, 4, 16, 8), "b", False,
         {"split_k": 4}),
        # boundaries: short K at a grid past one wave, and many tiles at m 64
        (151, 3584, 512, 64, "aiter ft 16x32, split-K 2", ft(2), "aiter ft 16x32, no K split", ft(1), "b", False,
         {"n_blocks": 112, "split_k": 2}),
        (151, 3584, 512, 8, "tagged split-K 2 (1,16,32,2,6)", arms.skw_split(3584, 512, 8, 1, 16, 32, 2, 6),
         "whole K, 4 waves split K (4,16,2)", arms.skw_wholek(3584, 512, 8, 4, 16, 2), "b", False,
         {"split_k": 2}),
        (151, 16384, 2048, 64, "aiter ft 16x32, split-K 2", ft(2), "aiter ft 16x32, no K split", ft(1), "b", False,
         {"n_blocks": 512, "split_k": 2}),
        (151, 16384, 2048, 64, "tagged split-K 4 (2,64,16,4,3)", arms.skw_split(16384, 2048, 64, 2, 64, 16, 4, 3),
         "whole K, 4 waves split K (4,64,4)", arms.skw_wholek(16384, 2048, 64, 4, 64, 4), "b", False,
         {"split_k": 4}),
    ]


def run():
    points, notes = [], []
    tasks = {}
    control_done = False
    for line, n, k, m, la, fa, lb, fb, claim, original, extra in places():
        key = (n, k, m)
        if key not in tasks:
            tasks[key] = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        task = tasks[key]
        case = task.cases[0]
        ok = True
        for label, fn in ((la, fa), (lb, fb)):
            acc = kb.accuracy(task, fn, case)["out"]
            notes.append(f"n={n} k={k} m={m} {label}: snr {acc['snr_db']:.1f} dB")
            if not (acc["snr_db"] >= MIN_SNR_DB and acc["nonfinite_match"]):
                ok = False
        if not ok:
            continue
        arms_ = {la: fa, lb: fb}
        if not control_done and line == 196:
            arms_[lb + " (again)"] = fb
        times = kb.time_kernels(task, case, arms_, baseline=True)
        notes.append(f"n={n} k={k} m={m} medians: " + ", ".join(
            f"{name} {sorted(v)[len(v) // 2]:.2f}" for name, v in times.items()))
        place = {"op": "gemm", "n": n, "k": k, "m": m, **extra}
        points.append(kb.point(place, times[la], times[lb], labels=(la, lb), claim=claim, original=original,
                               line=line))
        if lb + " (again)" in times:
            points.append(kb.point(place, times[lb], times[lb + " (again)"], labels=(lb, lb + " (again)"),
                                   control=True, line=line))
            control_done = True
    return {"points": points, "notes": notes,
            "finding": "split-K against whole K, same kernel otherwise, at one N-block, short K, many N-blocks "
                       "and the E113/E114 shapes"}


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1, default=str))
