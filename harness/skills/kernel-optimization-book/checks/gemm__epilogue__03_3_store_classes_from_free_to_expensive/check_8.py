"""gemm/epilogue.md section 3, line 159: "Issue all swaps first, then all stores. (E18) Only the two changes together,
dropping the hard-coded s_nop and the two-phase order, took the count from 80 to 0."  Also line 144's LDS-write counts
and line 118's permlane counts, read from the final ISA.

E18's kernel (Primus-Turbo MXFP4 dense GEMM) is not on this machine. The relation is measured in FlyDSL (E18's
toolchain) on the delivered bf16 GEMM N=7168 K=1536 with the packed row-merge epilogue (permlane16_swap through the
rocdl intrinsic, no hard-coded s_nop), in two issue orders, built from its source:
  n7168_k1536_rowmerge        : per fragment pair cvt -> 2 swaps -> 16 B store (interleaved in source)
  n7168_k1536_rowmerge_2phase : every swap of the epilogue first, then every store
s_nop counts come from FlyDSL's final-ISA dump (isa_count.py, run in a subprocess per arm and m); the time from the
kbcheck ruler. ISA counts of the other arms of check_1 / check_7 at m=893 are recorded beside them.
"""
import sys; sys.path.insert(0, "/exp")
import json
import os
import subprocess
import kbcheck as kb

META = {"order": "gemm__epilogue__03_3_store_classes_from_free_to_expensive", "page": "gemm/epilogue.md",
        "statements": [159, 144, 118]}
HERE = os.path.dirname(os.path.abspath(__file__))
T = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n7168_k1536/f3ec187fc9c5a36c.json"
TILES = {893: "128x128 nonpersistent", 2732: "160x256 persistent 8-wave", 16384: "256x256 persistent 8-wave"}


def isa(arm, m):
    out = subprocess.run([sys.executable, os.path.join(HERE, "isa_count.py"), arm, str(m)], capture_output=True,
                         text=True, check=True).stdout
    return json.loads(next(l for l in out.splitlines() if l.startswith("ISA_COUNTS "))[len("ISA_COUNTS "):])


def run():
    points = []
    for m in TILES:
        for arm, order in (("n7168_k1536_rowmerge", "interleaved"), ("n7168_k1536_rowmerge_2phase", "all swaps first")):
            c = isa(arm, m)
            assert c["snr_db"] > 40, (arm, m, c)
            place = {"op": "gemm", "dtype": "bf16", "n": 7168, "k": 1536, "m": m, "tile": TILES[m],
                     "epilogue": "row merge, packed, intrinsic swaps", "source_order": order}
            points.append(kb.value(place, [float(c["s_nop"])], what="s_nop in final ISA", unit="", line=159))
            points.append(kb.value(dict(place), [float(c["v_permlane16_swap"])], what="v_permlane16_swap in final ISA",
                                   unit="", line=159))
    for arm, what in (("delivered", "CShuffle fed by swapped operands"), ("n7168_k1536_unswap", "CShuffle fed by natural operands"),
                      ("n7168_k1536_rowmerge", "row merge, packed"), ("n7168_k1536_rowmerge_f32", "row merge, f32")):
        c = isa(arm, 893)
        place = {"op": "gemm", "dtype": "bf16", "n": 7168, "k": 1536, "m": 893, "tile": TILES[893], "epilogue": what}
        line = 144 if "CShuffle" in what else 118
        for key in (("ds_write_b16", "ds_write2_b64") if line == 144 else ("v_permlane16_swap", "s_nop")):
            points.append(kb.value(dict(place), [float(c[key])], what=f"{key} in final ISA", unit="", line=line))
    task = kb.Task(kb.schema_text(T, workloads=[{"m": m} for m in TILES]))
    inter = kb.load_dir(os.path.join(HERE, "n7168_k1536_rowmerge"))
    phase = kb.load_dir(os.path.join(HERE, "n7168_k1536_rowmerge_2phase"))
    for case in task.cases:
        m = int(case.split("=")[1])
        for k in (inter, phase):
            assert kb.accuracy(task, k.run, case)["out"]["snr_db"] > 40
        arms = {"phase": phase.run, "inter": inter.run}
        if m == 893:
            arms["phase_again"] = phase.run
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "dtype": "bf16", "n": 7168, "k": 1536, "m": m, "tile": TILES[m]}
        points.append(kb.point(dict(place), t["phase"], t["inter"],
                               labels=("row merge, all swaps then all stores", "row merge, swap and store per pair"),
                               claim="a", line=159))
        if m == 893:
            points.append(kb.point(dict(place), t["phase"], t["phase_again"],
                                   labels=("all swaps first", "all swaps first again"), control=True, line=159))
    return {"points": points, "finding": "issue order of intrinsic permlane swaps and stores in FlyDSL: s_nop count and time"}
