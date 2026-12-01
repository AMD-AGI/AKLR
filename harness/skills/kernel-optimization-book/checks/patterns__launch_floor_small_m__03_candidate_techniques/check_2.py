"""patterns/launch_floor_small_m.md, section "Candidate techniques", line 53 (unmarked; cites S21, S22, S23, S32):
"Kernel-argument preload — `gemm/small_m.md` §6 — can trim `F` past small M (S21), but not on every kernel or at
every M: it was slower at some M on other kernels (S32); time it per M bucket. Pass operands as `fx.Pointer` ... and
confirm `.amdhsa_user_sgpr_kernarg_preload_length` > 0 in the ISA (S23)."

Check 2: the kernels S32/E138 names as slower with preload. Arms as in check_1: delivered
(preload-count 16 / 6+16) and the count set to 0.
Check 1 arms: two delivered FlyDSL GEMMs, each as delivered (amdgpu-kernarg-preload-count 5/16 in skw.py/tiled.py of
gemm_n1536_k7168, 6 in gemm_n6144_k1536) and the same sources with the count set to 0 (folders *_nopreload).
ISA read when building this check: preload arms .amdhsa_user_sgpr_kernarg_preload_length 9 (skw split-K), 2 (tiled),
6 (n6144 gemm); no-preload arms 0. Claim given to every point: preload (arm a) is faster.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "patterns__launch_floor_small_m__03_candidate_techniques",
        "page": "patterns/launch_floor_small_m.md", "statements": [53]}
HERE = Path(__file__).resolve().parent
P = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"
KERNELS = [
    # the kernels E138 (S32) names as slower with preload: n2048 k2048 at m=16, n7168 k512 at m=16 and 32
    ("n2048_k2048", P + "gemm_n2048_k2048/340a6d0c546989bc.json", {"n": 2048, "k": 2048}, [16, 64, 128]),
    ("n7168_k512", P + "gemm_n7168_k512/65d1e15ba917d093.json", {"n": 7168, "k": 512}, [14, 28, 112]),
]


def run():
    points = []
    accs = []
    for name, tmpl, axes, ms in KERNELS:
        task = kb.Task(kb.schema_text(tmpl, axes=axes, workloads=[{"m": m} for m in ms]))
        pre = kb.load_dir(HERE / f"{name}_preload")
        nopre = kb.load_dir(HERE / f"{name}_nopreload")
        for case in task.cases:
            m = int(case.split("=")[1])
            for label, k in (("preload", pre), ("nopreload", nopre)):
                snr = kb.accuracy(task, k.run, case)["out"]["snr_db"]
                assert snr > 40, (name, case, label, snr)   # delivered kernel reads 47-88 dB at these cases
                accs.append(f"{name} {case} {label} {snr:.1f}dB")
            arms = {"preload": pre.run, "nopreload": nopre.run}
            control = name == "n2048_k2048" and m == 16
            if control:
                arms["preload_again"] = pre.run
            t = kb.time_kernels(task, case, arms)
            place = {"op": "gemm", **axes, "m": m,
                     "kernel": f"delivered gemm_{name}"}
            points.append(kb.point(place, t["preload"], t["nopreload"],
                                   labels=("kernarg preload on", "kernarg preload off"),
                                   claim="a", original=False, line=53))
            if control:
                points.append(kb.point(place, t["preload"], t["preload_again"],
                                       labels=("kernarg preload on", "kernarg preload on (again)"),
                                       control=True, line=53))
    return {"points": points, "accuracy": accs,
            "finding": "kernarg preload on vs off, same sources, the two kernels E138 names (n2048 k2048, n7168 k512)"}
