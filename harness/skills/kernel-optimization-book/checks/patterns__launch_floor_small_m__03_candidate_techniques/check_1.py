"""patterns/launch_floor_small_m.md, section "Candidate techniques", line 53 (unmarked; cites S21, S22, S23, S32):
"Kernel-argument preload — `gemm/small_m.md` §6 — can trim `F` past small M (S21), but not on every kernel or at
every M: it was slower at some M on other kernels (S32); time it per M bucket. Pass operands as `fx.Pointer` ... and
confirm `.amdhsa_user_sgpr_kernarg_preload_length` > 0 in the ISA (S23)."

Arms: two delivered FlyDSL GEMMs, each as delivered (amdgpu-kernarg-preload-count 5/16 in skw.py/tiled.py of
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
    # name, template, axes, m places (skw split-K classes up to m=512, tiled above), structure label
    ("n1536_k7168", P + "gemm_n1536_k7168/033eae1b7b36c5ae.json", {"n": 1536, "k": 7168}, [1, 16, 64, 240, 1030, 4100]),
    ("n6144_k1536", P + "gemm_n6144_k1536/2ad128ac8ad9facc.json", {"n": 6144, "k": 1536}, [1, 16, 32, 128]),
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
            control = name == "n1536_k7168" and m == 16
            if control:
                arms["preload_again"] = pre.run
            t = kb.time_kernels(task, case, arms)
            place = {"op": "gemm", **axes, "m": m,
                     "kernel": ("skw split-K, fold in launch" if m <= 512 else "tiled four-wave") if name == "n1536_k7168"
                     else "delivered n6144_k1536 gemm"}
            points.append(kb.point(place, t["preload"], t["nopreload"],
                                   labels=("kernarg preload on", "kernarg preload off"),
                                   claim="a", original=False, line=53))
            if control:
                points.append(kb.point(place, t["preload"], t["preload_again"],
                                       labels=("kernarg preload on", "kernarg preload on (again)"),
                                       control=True, line=53))
    return {"points": points, "accuracy": accs,
            "finding": "kernarg preload on vs off, same sources, two delivered FlyDSL GEMMs, m 1..4100"}
