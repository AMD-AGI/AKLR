"""patterns/memory_bound.md § Candidate techniques, line 75:

"Prefetch, deeper stages ... when independent work can fill the latency (S24); ... and a prefetch that pushes the
kernel over a register tier lowers occupancy: on a HIP bf16 GEMM it lost 6.1% from 3 to 2 waves per SIMD and broke
about even from 4 to 3 (field, E7); re-read the counts and time it (S26)."
E7: one-stage register prefetch of the next K step, hand-written HIP bf16 GEMM 8192x6144x1024, 128x128x32 tiles,
placeholder registers: 168 -> 184 VGPRs (3 -> 2 waves/SIMD) +6.1%; 128 -> 144 (4 -> 3) +2.1%, no clear difference.

E7's HIP microbenchmark is not on this machine. The same relation is built here on a Triton bf16 NT GEMM with the
same tile (128x128x32, 4 waves, one tile per workgroup, folder tgemm_pad): prefetch = Triton num_stages 2 (the next K
tile's loads issued before this tile's MFMAs) against num_stages 1; placeholder registers = an empty inline-asm
statement after the K loop that clobbers v{pad-1}, so .vgpr_count is pad with no extra work (read back from the
AMDGCN metadata at every place). Waves per SIMD = floor(512 / ceil8(vgpr)), one 4-wave workgroup per SIMD set.
Axes: tiles per CU (12 at E7's shape, 3, 1), K steps per tile (8, 32, 128).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "patterns__memory_bound__03_candidate_techniques", "page": "patterns/memory_bound.md",
        "statements": [75]}
HERE = Path(__file__).resolve().parent
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"

ARMS = {  # label -> knobs
    "no prefetch, 4 waves (natural regs)": dict(stages=1, pad=0),
    "prefetch, 4 waves (natural regs)": dict(stages=2, pad=0),
    "no prefetch, pad 128 regs, 4 waves": dict(stages=1, pad=128),
    "prefetch, pad 144 regs, 3 waves": dict(stages=2, pad=144),
    "no prefetch, pad 168 regs, 3 waves": dict(stages=1, pad=168),
    "prefetch, pad 168 regs, 3 waves": dict(stages=2, pad=168),
    "prefetch, pad 184 regs, 2 waves": dict(stages=2, pad=184),
}
PLACES = [  # (key, m, n, k)
    ("e7", 8192, 6144, 1024),     # E7's shape: 3072 tiles = 12 per CU, 32 K steps
    ("longk", 8192, 6144, 4096),  # 128 K steps
    ("shortk", 8192, 6144, 256),  # 8 K steps
    ("3pcu", 4096, 3072, 1024),   # 768 tiles = 3 per CU: at 3 waves one round, at 2 waves two
    ("1pcu", 2048, 2048, 4096),   # 256 tiles = 1 per CU: occupancy above 1 cannot be used
]


def waves(v):
    return 512 // (-(-v // 8) * 8)


def run():
    kern = kb.load_dir(HERE / "tgemm_pad")
    notes, runs, cases, task0 = [], {}, {}, None
    for key, m, n, k in PLACES:
        task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        task0 = task0 or task
        case = task.cases[0]
        cases[key] = case
        call = task.kernel_call(case)  # every arm of a place on the same tensors
        for name, c in ARMS.items():
            fn = (lambda c=c, **kw: kern.run(**kw, **c))
            acc = kb.accuracy(task, fn, case)["out"]
            assert acc["snr_db"] > 40.0, (key, name, acc)  # same K order in every arm; held to 40 dB vs the baseline
            v, ag, spill = kern.regs(**c)
            assert spill == 0, (key, name, v, spill)
            notes.append(f"{key} {case} n={n} k={k} | {name}: vgpr {v} agpr {ag} -> {waves(v + ag)} waves/SIMD, "
                         f"SNR {acc['snr_db']:.1f} dB")
            runs[f"{key} | {name}"] = (lambda fn=fn, call=call: fn(**call))
    runs["e7 | control copy"] = runs["e7 | prefetch, pad 184 regs, 2 waves"]
    t = kb.time_arms(task0, runs)

    def place(key, **extra):
        m = int(cases[key].split("=")[1])
        _, _, n, k = next(p for p in PLACES if p[0] == key)
        return {"op": "gemm", "m": m, "n": n, "k": k, "tile": "128x128x32", "tiles": (m // 128) * (n // 128),
                "k_steps": k // 32, **extra}

    R = lambda key, name: t[f"{key} | {name}"]
    pts = [kb.point(place("e7"), R("e7", "prefetch, pad 184 regs, 2 waves"), R("e7", "control copy"),
                    labels=("prefetch, pad 184, 2 waves", "prefetch, pad 184, 2 waves (copy)"), control=True, line=75)]
    for key, *_ in PLACES:
        o = key == "e7"
        # E7 pair 1: prefetch crossing 3 -> 2 waves loses (claim: no prefetch faster)
        pts.append(kb.point(place(key, tier="3->2"), R(key, "prefetch, pad 184 regs, 2 waves"),
                            R(key, "no prefetch, pad 168 regs, 3 waves"),
                            labels=("prefetch at 184 VGPRs, 2 waves/SIMD", "no prefetch at 168 VGPRs, 3 waves/SIMD"),
                            claim="b", original=o, line=75))
        # E7 pair 2: prefetch crossing 4 -> 3 waves breaks about even (claim: tie)
        pts.append(kb.point(place(key, tier="4->3"), R(key, "prefetch, pad 144 regs, 3 waves"),
                            R(key, "no prefetch, pad 128 regs, 4 waves"),
                            labels=("prefetch at 144 VGPRs, 3 waves/SIMD", "no prefetch at 128 VGPRs, 4 waves/SIMD"),
                            claim="tie", original=o, line=75))
        # the tier alone, prefetch in both arms: 3 -> 2 waves
        pts.append(kb.point(place(key, tier="3->2, prefetch both"), R(key, "prefetch, pad 184 regs, 2 waves"),
                            R(key, "prefetch, pad 168 regs, 3 waves"),
                            labels=("prefetch at 184 VGPRs, 2 waves/SIMD", "prefetch at 168 VGPRs, 3 waves/SIMD"),
                            claim="b", line=75))
        # the prefetch alone, no tier crossed (100 -> 114 VGPRs, 4 waves both)
        pts.append(kb.point(place(key, tier="none (4 waves both)"), R(key, "prefetch, 4 waves (natural regs)"),
                            R(key, "no prefetch, 4 waves (natural regs)"),
                            labels=("prefetch, 114 VGPRs, 4 waves/SIMD", "no prefetch, 100 VGPRs, 4 waves/SIMD"),
                            line=75))
    return {"points": pts, "notes": notes,
            "finding": "Triton bf16 GEMM 128x128x32: one-stage prefetch with placeholder VGPRs across the 4->3 and 3->2 "
                       "waves/SIMD tiers, at 12, 3 and 1 tiles per CU and 8-128 K steps"}
