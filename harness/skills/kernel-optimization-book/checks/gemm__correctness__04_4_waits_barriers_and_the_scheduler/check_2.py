"""gemm/correctness.md, section "4. Waits, barriers and the scheduler".

line 142 (E22, E27): "No result may depend on a workgroup that may not have started. A spin on another workgroup's
  flag or data assumes that workgroup is running; on a stream limited to part of the CUs, or beside another process,
  it may not be, and a capped spin that then writes anyway returns garbage. A split-K GEMM in which every split polled
  for all the others returned millions of NaN on a 16-CU stream; a HIP probe of that design returned NaN on 16- to
  128-CU streams, and with only the split dispatched last waiting for the earlier ones, it and a FlyDSL bf16 GEMM with
  N 6144 x K 7168 (built that way) returned none (E27). Fold split-K by arrival instead ..."

E22's kernel (the capped-poll n6144 k16384 split-K of the tuning run) is not on this machine; its arrival-fold
rewrite is (delivered gemm_n6144_k16384, 83ba6c53658c6b24), and so is E27's FlyDSL n6144 k7168 GEMM whose last split
polls the others (delivered gemm_n6144_k7168, d0569f6d21f1ccad). probes.hip rebuilds E27's HIP probe: fp32 split-K,
8 splits, 256 lanes a tile, workgroup = split * T + tile (split 7 dispatched last), every split publishing its partial
(sc0 sc1) and raising its flag to the call's epoch; splitk_all: every split polls all others (at most 20000 polls,
s_sleep 2 each) and writes its 1/8 of the tile, NaN where a flag never came; splitk_last: only split 7 polls and
writes the whole tile. Axis: the grid (T*8 workgroups) against the workgroups the stream can hold (8 a CU here:
16 CUs hold 128, 128 CUs 1024, the GPU 2048), and a second launch beside it.
Readings: launches with any NaN, per cell; delivered kernels: launches whose output differs bitwise from its
full-GPU output on the same inputs.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/exp")
import kbcheck as kb
from _common import child, ruler_control

META = {"order": "gemm__correctness__04_4_waits_barriers_and_the_scheduler", "page": "gemm/correctness.md",
        "statements": [142]}
NAMES = {"splitk_all": "every split polls all others (capped, then NaN)",
         "splitk_last": "only the split dispatched last polls"}
DELIVERED = [("/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k7168/d0569f6d21f1ccad.json", [16, 64, 112, 512, 893],
              "FlyDSL bf16 split-K GEMM, last split polls the others (delivered)", 6144, 7168),
             ("/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k16384/83ba6c53658c6b24.json", [256, 512],
              "FlyDSL bf16 split-K GEMM, arrival fold (delivered)", 6144, 16384)]


def run():
    points, log = [], []
    for T in (16, 64, 256, 512):
        res = child("probe.py", {"splitk": {"S": 8, "KC": 16, "T": T, "masks": [16, 32, 64, 128], "launches": 5,
                                            "cap": 20000}})
        log += res["log"]
        for r in res["splitk"]:
            place = {"op": "split-K poll probe (fp32, 8 splits)", "tiles": T, "workgroups": T * 8,
                     "design": NAMES[r["variant"]], "stream": r["stream"]}
            orig = T == 64 and "beside" not in r["stream"]
            points.append(kb.value(place, [r["nan_launches"]], what=f"launches of {r['launches']} with NaN",
                                   unit="launches", line=142, original=orig, nan_elements=r["nan_elements"]))
    for path, ms, name, n, k in DELIVERED:
        res = child("probe_delivered.py", {"kernel": path, "m": ms, "launches": 5, "masks": [16, 64]}, timeout=900)
        for r in res:
            place = {"op": "gemm", "n": n, "k": k, "m": r["m"], "design": name, "stream": r["stream"]}
            points.append(kb.value(place, [r["bad_launches"]], what=f"launches of {r['launches']} differing bitwise from the full-GPU output",
                                   unit="launches", line=142, original=k == 7168, nan_elements=r["nan_elements"],
                                   snr_db_vs_baseline=r["snr_db_vs_baseline"]))
            log.append(f"{name} m={r['m']} {r['stream']}: {r['bad_launches']}/{r['launches']} differ, NaN {r['nan_elements']}")
    points.append(ruler_control(142))
    bad = [p for p in points if p.get("kind") == "value" and p["median"] > 0]
    return {"points": points, "log": log,
            "finding": "launches with NaN or differing: " + "; ".join(f"{kb.place_text(p['place'])}: {p['median']:.0f}" for p in bad)}
