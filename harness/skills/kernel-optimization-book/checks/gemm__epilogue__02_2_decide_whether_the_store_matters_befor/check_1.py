"""gemm/epilogue.md § 2 "Decide whether the store matters before changing it", line 75 (E43, E37):

"On four bf16 GEMMs at m 512–4096, deleting only the final global C store took 6.322–15.751% off the kernel time in
paired cold-cache readings at every M timed: N=2048, K=2048: 6.604%/8.273% at m=2048/4096; N=3584, K=512:
15.751%/9.903%/8.757% at m=1024/2048/4096; N=6144, K=1536: 6.322% at m=4096; N=7168, K=512: 11.138%/13.941% at
m=512/1024 (m=256 not measured). Read it as roughly the most store work can return there ..."

Also the ablation (1) "delete the whole store" of line 69, as a general relation on the bf16 GEMMs that are here.

Arms: the delivered FlyDSL kernel of each shape (m 256..4096 table), and the same source with its one C-store
helper `_bstore` replaced by an empty side-effect inline asm that consumes the stored register (a sink), everything
else (LDS staging, MFMA, conversion) unchanged. Its output is not written by design: only the intact arm's accuracy
is checked. Places: the evidence's (shape, m) and m=256 of every shape (the "not measured" one) plus m=4096 at
N=7168 and m=256/512 at N=2048 / m=256 at N=6144.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb
import torch

META = {"order": "gemm__epilogue__02_2_decide_whether_the_store_matters_befor", "page": "gemm/epilogue.md",
        "statements": [75, 69]}

HERE = Path(__file__).resolve().parent
IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"
TEMPLATE = IMPLS + "gemm_n1024_k7168/339a1e8f35d37e20.json"
SHAPES = {  # (n, k): (delivered kernel, {m: saving % the page gives, None: not on the page})
    (2048, 2048): ("gemm_n2048_k2048/5a9a1fa180113692.json", {256: None, 512: None, 2048: 6.604, 4096: 8.273}),
    (3584, 512): ("gemm_n3584_k512/ecae7e3c4af063b2.json", {256: None, 1024: 15.751, 2048: 9.903, 4096: 8.757}),
    (6144, 1536): ("gemm_n6144_k1536/d98f240e6ff6c6bb.json", {256: None, 4096: 6.322}),
    (7168, 512): ("gemm_n7168_k512/869d8015b4aaff53.json", {256: None, 512: 11.138, 1024: 13.941, 4096: None}),
}
CONTROL = (3584, 512, 1024)
INTACT = "intact delivered (buffer store of C)"
DELETED = "C store deleted, data to asm sink"


def run():
    only = os.environ.get("CHECK_ONLY")  # "n,k" to probe one shape while writing the check
    points, notes = [], []
    for (n, k), (impl, ms) in SHAPES.items():
        if only and only != f"{n},{k}":
            continue
        intact = kb.load_impl(IMPLS + impl)
        deleted = kb.load_dir(HERE / f"gemm_n{n}_k{k}_nostore")
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
        for case in task.cases:
            m = int(case.split("=")[1])
            acc = kb.accuracy(task, intact.run, case)["out"]
            assert acc["snr_db"] > 40, (n, k, m, acc)  # bf16 GEMM against the baseline: tens of dB
            call = task.kernel_call(case)  # the deletion arm must write no C: a NaN-filled out stays NaN
            with kb.card():
                call["out"].fill_(float("nan"))
                deleted.run(**call)
                torch.cuda.synchronize()
            assert bool(call["out"].isnan().all()), (n, k, m, "deletion arm wrote C")
            kernels = {INTACT: intact.run, DELETED: deleted.run}
            control = (n, k, m) == CONTROL
            if control:
                kernels[INTACT + " (again)"] = intact.run
            t = kb.time_kernels(task, case, kernels)
            place = {"op": "gemm", "n": n, "k": k, "m": m, "dtype": "bf16"}
            claimed = ms[m]
            p = kb.point(place, t[DELETED], t[INTACT], labels=(DELETED, INTACT), claim="a",
                         original=claimed is not None, line=75)
            p["saving_pct"] = 100.0 * (1 - 1 / p["ratio"])
            p["claimed_saving_pct"] = claimed
            p["intact_snr_db"] = acc["snr_db"]
            points.append(p)
            notes.append(f"n{n} k{k} m{m}: saving {p['saving_pct']:.2f}% (page {claimed})")
            if control:
                points.append(kb.point(place, t[INTACT], t[INTACT + " (again)"],
                                       labels=(INTACT, INTACT + " (again)"), control=True, line=75))
    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    import json
    print(json.dumps(run()["finding"]))
