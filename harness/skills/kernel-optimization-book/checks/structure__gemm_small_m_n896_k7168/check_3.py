"""Delivered fp32-output kernel at the same N x K, with a bf16 store, against p1A and p1B; order
structure__gemm_small_m_n896_k7168, statement 3:

"The repository has delivered kernels at this very N x K with float32 output (gemm_out_float32_n896_k7168, four
definitions, m 1 to 16384). Whether their structure, with a bf16 store, beats p1A and p1B at m 1-256."

Arms:
  f32k: gemm_out_float32_n896_k7168/b80cb08b68cf6efd (the definition covering m 1-16384), its small-m path with the
        FP32 sums rounded to bf16 at the store (f32k_bf16/, a three-line change; tiles, ring and fold untouched):
        4 waves split K inside the workgroup, LDS ring, no K split across workgroups, 224 workgroups at every m
        (TM x TN 16x4 at m <= 8, 16x8, 16x16, 16x16, 32x16, 32x32 at m 16, 32, 64, 128, 256)
  p1A, p1B: the lanes' kernels (copies beside this file)
For statement 4 (what the time above the byte bound is), p1A at another K-split depth, one knob of its table:
  m 64 split 4 instead of 8, m 256 split 8 instead of 4 (tiles, fold and placement unchanged).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "structure__gemm_small_m_n896_k7168", "page": "gemm/small_m.md", "statements": [3, 4]}
HERE = Path(__file__).resolve().parent
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
N, K = 896, 7168
MS = (1, 2, 4, 8, 16, 64, 128, 256)
F_TILE = {1: "16x4", 2: "16x4", 4: "16x4", 8: "16x4", 16: "16x8", 64: "16x16", 128: "32x16", 256: "32x32"}


def run():
    f32k = kb.load_dir(HERE / "f32k_bf16")
    p1a = kb.load_dir(HERE / "p1A")
    p1b = kb.load_dir(HERE / "p1B")
    p1a_s = kb.load_dir(HERE / "p1A")
    p1a_s._SR_CONFIG[64] = (64, 32, 4, 8, 4, 2, 1, 2, 4, 1, 0)
    p1a_s._SR_CONFIG[256] = (64, 64, 8, 7, 4, 2, 1, 2, 4, 2, 1)
    p1a_s._launcher.cache_clear()
    depth = {64: ("split 8", "split 4"), 256: ("split 4", "split 8")}
    task = kb.Task(kb.schema_text(GEMM, axes={"n": N, "k": K}, workloads=[{"m": m} for m in MS]))
    points, notes = [], []
    for case in task.cases:
        m = int(case.split("=")[1])
        place = {"op": "gemm", "n": N, "k": K, "m": m}
        f_label = f"delivered fp32 kernel, bf16 store: {F_TILE[m]} tile, 4 waves split K, no K split, 224 WGs"
        try:
            for name, mod in (("f32k", f32k), ("p1A", p1a), ("p1B", p1b)):
                acc = kb.accuracy(task, mod.run, case)["out"]
                notes.append(f"m={m} {name} snr {acc['snr_db']:.1f} dB")
                assert acc["snr_db"] > 40, (m, name, acc)
            arms = {"f32k": f32k.run, "p1A": p1a.run, "p1B": p1b.run}
            if m == 16:
                arms["f32k_again"] = f32k.run
            if m in depth:
                acc = kb.accuracy(task, p1a_s.run, case)["out"]
                notes.append(f"m={m} p1A {depth[m][1]} snr {acc['snr_db']:.1f} dB")
                assert acc["snr_db"] > 40, (m, "p1A split", acc)
                arms["p1A_split"] = p1a_s.run
            t = kb.time_kernels(task, case, arms)
        except Exception as error:  # noqa: BLE001
            notes.append(f"m={m} failed: {type(error).__name__}: {error}")
            continue
        points.append(kb.point(place, t["f32k"], t["p1A"], labels=(f_label, "p1A (lane A kernel)"), line=3,
                               original=True))
        points.append(kb.point(place, t["f32k"], t["p1B"], labels=(f_label, "p1B (lane B kernel)"), line=3,
                               original=True))
        if m in depth:
            points.append(kb.point(place, t["p1A"], t["p1A_split"], labels=(f"p1A, {depth[m][0]} (its table)",
                                   f"p1A, {depth[m][1]}"), line=4))
        if m == 16:
            points.append(kb.point(place, t["f32k"], t["f32k_again"], labels=(f_label, f_label + " (again)"),
                                   control=True, line=3))
    return {"points": points, "notes": notes,
            "finding": "the delivered N896 fp32 kernel's structure with a bf16 store against p1A and p1B at m 1-256"}
