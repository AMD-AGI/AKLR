"""patterns/lds_bank_conflicts.md, section "Candidate techniques" (no evidence lines; S-pointers only):

L58 "XOR swizzle on 16-byte slots, composed into the layout ... one function keys the writer and the reader (S22);
     re-measure it, a derived swizzle is not automatically better (S23)."
L65 "Re-map waves so co-resident pairs do not share the heavy fragment ... state the wave_id -> (wave_m, wave_n)
     mapping explicitly (S29)."
L67 "Fewer LDS reads per MAC with a 2x2 wave split ... on long K; race it against the 8-wave design (S30, S31)."

Kernel: the p3A bf16 GEMM of /shared/ab_kernels (four-wave FlyDSL tile, A and B through an XOR-swizzled LDS ring
by buffer_load...lds DMA, n = 3072), copied as p3A_src.py; gen_variants.py writes the v_* folders with knobs:
  swizzle off (writer and reader slot = column, no XOR), wave_id -> (wid % WM, wid // WM) instead of
  (wid // WN, wid % WN), and the wave split forced to 2x2 or 4x1. K = 1024 (the task's) and K = 4096 (longer K,
  the delivered per-m configs reused with only K changed).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "patterns__lds_bank_conflicts__03_candidate_techniques", "page": "patterns/lds_bank_conflicts.md",
        "statements": [58, 65, 67]}
HERE = Path(__file__).resolve().parent
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
MS = (512, 1024, 2048, 4096)
# the delivered configs: 4x1 waves at m = 1024, 2x2 elsewhere
DELIVERED_SPLIT = {512: "2x2", 1024: "4x1", 2048: "2x2", 4096: "2x2"}


def run():
    points = []
    for k in (1024, 4096):
        task = kb.Task(kb.schema_text(GEMM, axes={"n": 3072, "k": k}, workloads=[{"m": m} for m in MS]))
        ker = {name: kb.load_dir(HERE / f"v_{name}_k{k}") for name in ("base", "noswz", "wmap", "split2x2", "split4x1")}
        for case in task.cases:
            m = int(case.split("=")[1])
            alt = "split2x2" if m == 1024 else "split4x1"
            names = ["base", "noswz", "wmap", alt]
            for name in names:
                acc = kb.accuracy(task, ker[name].run, case)["out"]
                assert acc["snr_db"] > 80, (k, m, name, acc)   # the delivered kernel reads 87-91 dB here
            arms = {n: ker[n].run for n in names}
            arms["base_again"] = ker["base"].run
            t = kb.time_kernels(task, case, arms)
            place = {"op": "gemm", "n": 3072, "k": k, "m": m, "kernel": "p3A four-wave LDS-DMA ring",
                     "wave_split": DELIVERED_SPLIT[m]}
            points.append(kb.point(place, t["base"], t["base_again"], labels=("delivered config", "delivered config again"),
                                   control=True, line=58))
            points.append(kb.point(place, t["base"], t["noswz"],
                                   labels=("XOR swizzle on 16-byte slots", "no swizzle, plain row-major slots"),
                                   claim="a", line=58))
            points.append(kb.point(place, t["base"], t["wmap"],
                                   labels=("wave_id -> (wid // WN, wid % WN)", "wave_id -> (wid % WM, wid // WM)"),
                                   claim="tie", line=65))
            if m == 1024:
                points.append(kb.point(place, t["split2x2"], t["base"], labels=("2x2 wave split", "4x1 wave split"),
                                       claim="a" if k >= 4096 else None, line=67))
            else:
                points.append(kb.point(place, t["base"], t["split4x1"], labels=("2x2 wave split", "4x1 wave split"),
                                       claim="a" if k >= 4096 else None, line=67))
    return {"points": points,
            "finding": "swizzle on/off, wave relabel and 2x2 vs 4x1 wave split of one four-wave bf16 GEMM at n 3072, k 1024 and 4096, m 512-4096"}
