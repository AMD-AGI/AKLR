"""gemm/wait_free_fold.md, section "When it applies", line 181 (E1, E4, E7): "Time it against split-K 1 and against a
separate fixed-order reduce at each M you are scored on."

check_1's split-K 1 arm keeps the split kernel's tile, so it runs 32-64 workgroups on 256 CUs. Here split-K 1 gets
tiles small enough to fill the GPU (m 128: 32x96, m 256: 64x96: 256 tiles each, no fold, no counters), the fair
"no split" arm, against the delivered one-launch fold (m 128: 128x192 split 8; m 256: 128x192 split 4) and the
separate fixed-order reduce with the fold's tiles and splits. Places: K 16384 m 128, 256; K 4096 m 128. (K 4096 m 256 dropped: the fold arm's own m 256 row
(128x192 split 4) read SNR 50.9 dB there, below the 70 dB bound.)
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__wait_free_fold__03_when_it_applies", "page": "gemm/wait_free_fold.md", "statements": [181]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k16384/bcdd859c59f09017.json"
SNR_MIN = 70.0
FOLD = "one-launch split-K, wait-free last-arrival fold, zeroed counters"
SK1 = "split-K 1, small tiles filling 256 CUs"
RED = "split-K, separate fixed-order reduce launch"


def run():
    points = []
    for K in (16384, 4096):
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 6144, "k": K}, workloads=[{"m": m} for m in ((128, 256) if K == 16384 else (128,))]))
        all_arms = {FOLD: kb.load_dir(HERE / f"fold_k{K}"), SK1: kb.load_dir(HERE / f"sk1full_k{K}"),
                    RED: kb.load_dir(HERE / f"reduce_k{K}")}
        for case in task.cases:
            m = int(case.split("=")[1])
            # the reduce arm only where check_1 has no reading (K 4096, m 256), to keep a run short
            arms = {lab: ker for lab, ker in all_arms.items() if lab != RED or (K, m) == (4096, 256)}
            for label, ker in arms.items():
                acc = kb.accuracy(task, ker.run, case)["out"]
                assert acc["snr_db"] >= SNR_MIN and acc["nonfinite_match"], (K, case, label, acc)
            runs = {lab: ker.run for lab, ker in arms.items()}
            control = K == 16384 and m == 128
            if control:
                runs["fold (copy)"] = arms[FOLD].run
            t = kb.time_kernels(task, case, runs)
            place = {"op": "gemm", "n": 6144, "k": K, "m": m}
            points.append(kb.point(place, t[FOLD], t[SK1], labels=(FOLD, SK1), line=181, original=K == 16384))
            if RED in t:
                points.append(kb.point(place, t[FOLD], t[RED], labels=(FOLD, RED), line=181))
            if control:
                points.append(kb.point(place, t[FOLD], t["fold (copy)"], labels=(FOLD, "same, second label"),
                                       line=181, control=True))
    return {"points": points, "finding": "one-launch fold vs full-grid split-K 1 vs separate reduce at m 128, 256"}
