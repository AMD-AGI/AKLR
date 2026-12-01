"""gemm/wait_free_fold.md, Cost and risk, line 246 (E4, E5), and the saving half of line 250:

  "Zeroing per-call counters adds one kernel to every split-K call: (field, E5) one `torch.zeros(64, int32)`
   before a bf16 GEMM (N=4096, K=2048, m=128) took the call from 8.013 to 11.909 µs. Against counters kept in
   state that outlives the call: (field, E4) 4.2 µs at m=32, 4.2 at m=64, 4.7 at m=128, 3.1 at m=256 and 4.1
   at m=512."
  "Counters kept across calls, zeroed once and returned to 0 by the split that folds, save that kernel ..."

Arms:
  - E4's place: the delivered N 6144 x K 16384 split-K kernel (counters `torch.zeros` per call, the last split
    folds and resets its counter) against the same source with partials and counters cached per (device, stream, m),
    zeroed once (cached_n6144/kernel.py, a two-line change of run()). Delivered file covers m <= 128 only.
  - E5's relation, general: a delivered GEMM alone against the same call preceded by `torch.zeros(64, int32)`,
    at E5's place (N 4096, K 2048, m 128) and across kernel length (an N 128 GEMM at m 256, a ~95 us m=512 N 6144 GEMM).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__wait_free_fold__06_cost_and_risk", "page": "gemm/wait_free_fold.md", "statements": [246, 250]}

HERE = Path(__file__).resolve().parent
IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"
N6144_SMALL = IMPLS + "gemm_n6144_k16384/bcdd859c59f09017.json"   # m 1..128, split-K 4 at m 32..128
N6144_LARGE = IMPLS + "gemm_n6144_k16384/83ba6c53658c6b24.json"   # m 256..4096
N4096 = IMPLS + "gemm_n4096_k2048/1e5f6ad3b4de2f6f.json"         # m 1..128
N128 = IMPLS + "gemm_n128_k6144/c58e9c0252303d4c.json"           # m 256..2048


def with_zeros(run):
    import torch

    def wrapped(**call):
        torch.zeros(64, dtype=torch.int32, device=call["a"].device)
        return run(**call)
    return wrapped


def snr(task, run, case):
    return min(v.get("snr_db", -1) for v in kb.accuracy(task, run, case).values())


def run():
    points = []
    notes = []
    # E4: per-call zeroed counters vs counters kept across calls, same kernel source
    delivered = kb.load_impl(N6144_SMALL)
    cached = kb.load_dir(HERE / "cached_n6144")
    task = kb.Task(kb.schema_text(N6144_SMALL, axes={"n": 6144, "k": 16384}, workloads=[{"m": m} for m in (32, 64, 128)]))
    for case in task.cases:
        m = int(case.split("=")[1])
        s_d, s_c = snr(task, delivered.run, case), snr(task, cached.run, case)
        notes.append(f"n6144 {case} snr delivered {s_d:.1f} cached {s_c:.1f}")
        assert s_c >= min(s_d, 40) - 1, (case, s_d, s_c)
        t = kb.time_kernels(task, case, {"zero per call": delivered.run, "counters kept": cached.run})
        points.append(kb.point({"op": "gemm", "n": 6144, "k": 16384, "m": m, "split_k": 4},
                               t["counters kept"], t["zero per call"],
                               labels=("counters kept across calls (zeroed once, reset by folder)",
                                       "counters torch.zeros per call"),
                               claim="a", original=True, line=246))
    # E5's relation: one torch.zeros(64, int32) before a GEMM, across kernel length
    places = [(N4096, 4096, 2048, 128, True), (N4096, 4096, 2048, 8, False), (N128, 128, 6144, 256, False),
              (N6144_LARGE, 6144, 16384, 512, False)]
    for path, n, k, m, original in places:
        kern = kb.load_impl(path)
        task = kb.Task(kb.schema_text(path, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        notes.append(f"n{n} k{k} m{m} snr {snr(task, kern.run, case):.1f}")
        arms = {"gemm": kern.run, "zeros+gemm": with_zeros(kern.run)}
        if original:
            arms["gemm again"] = kern.run
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "n": n, "k": k, "m": m}
        points.append(kb.point(place, t["gemm"], t["zeros+gemm"],
                               labels=("GEMM alone", "torch.zeros(64,int32) then GEMM"),
                               claim="a", original=original, line=246))
        if original:
            points.append(kb.point(place, t["gemm"], t["gemm again"], labels=("GEMM alone", "GEMM alone again"),
                                   control=True, line=246))
    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    print(run())
