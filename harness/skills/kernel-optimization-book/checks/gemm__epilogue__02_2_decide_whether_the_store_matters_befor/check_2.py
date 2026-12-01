"""gemm/epilogue.md § 2 "Decide whether the store matters before changing it", line 69 (E7), measured on a bf16 GEMM
that is here (the evidence's gpt-oss MXFP4 grouped GEMM is not):

"Run three ablations of the epilogue: 1. Delete the whole store. ... 3. Same segments, fewer VALU instructions. ...
Only (1) moving means the store is byte- or bandwidth-bound ..."

Arms at N=2048 K=2048 (delivered FlyDSL kernel, m 512..4096 take its one-wave-per-K path whose epilogue converts
each f32 fragment to bf16 and buffer-stores bf16 pairs): intact; (1) C store deleted, data to an asm sink;
(3) every store kept at the same address and width but storing a constant zero, the f32 accumulators fed to an asm
sink instead of cvt + pack (no conversion VALU). Ablation (2) (same bytes, fewer segments) has no arm here.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb
import torch

META = {"order": "gemm__epilogue__02_2_decide_whether_the_store_matters_befor", "page": "gemm/epilogue.md",
        "statements": [69]}

HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
IMPL = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n2048_k2048/5a9a1fa180113692.json"
N, K, MS = 2048, 2048, (512, 2048, 4096)
INTACT = "intact delivered (cvt + bf16-pair buffer stores)"
DELETED = "(1) C store deleted, data to asm sink"
NOVALU = "(3) same stores of constant zero, no cvt/pack"


def run():
    intact = kb.load_impl(IMPL)
    deleted = kb.load_dir(HERE / "gemm_n2048_k2048_nostore")
    novalu = kb.load_dir(HERE / "gemm_n2048_k2048_novalu")
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": N, "k": K}, workloads=[{"m": m} for m in MS]))
    points, notes = [], []
    for case in task.cases:
        m = int(case.split("=")[1])
        acc = kb.accuracy(task, intact.run, case)["out"]
        assert acc["snr_db"] > 40, (m, acc)
        call = task.kernel_call(case)
        with kb.card():  # (3) writes every element of C (zeros), (1) writes none
            call["out"].fill_(float("nan"))
            novalu.run(**call)
            torch.cuda.synchronize()
            assert bool((call["out"] == 0).all()), (m, "ablation (3) missed elements of C")
            call["out"].fill_(float("nan"))
            deleted.run(**call)
            torch.cuda.synchronize()
            assert bool(call["out"].isnan().all()), (m, "ablation (1) wrote C")
        t = kb.time_kernels(task, case, {INTACT: intact.run, DELETED: deleted.run, NOVALU: novalu.run,
                                         INTACT + " (again)": intact.run})
        place = {"op": "gemm", "n": N, "k": K, "m": m, "dtype": "bf16"}
        p1 = kb.point(place, t[DELETED], t[INTACT], labels=(DELETED, INTACT), claim="a", line=69)
        p3 = kb.point(place, t[NOVALU], t[INTACT], labels=(NOVALU, INTACT), claim="tie", line=69)
        points += [p1, p3]
        if m == 2048:
            points.append(kb.point(place, t[INTACT], t[INTACT + " (again)"], labels=(INTACT, INTACT + " (again)"),
                                   control=True, line=69))
        notes.append(f"m{m}: (1) {100 * (1 - 1 / p1['ratio']):.2f}%, (3) {100 * (1 - 1 / p3['ratio']):.2f}%")
    return {"points": points, "finding": "time taken off by the ablation, N=2048 K=2048: " + "; ".join(notes)}


if __name__ == "__main__":
    print(run()["finding"])
