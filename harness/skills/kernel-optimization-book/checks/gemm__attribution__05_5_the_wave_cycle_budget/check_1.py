"""gemm/attribution.md, section 5 "The wave-cycle budget", lines 125 and 129 (evidence E18).

L125: "If `SQ_WAIT_ANY` rises while MFMA busy is unchanged, at the same waves per SIMD, expect the change to be slower.
       On a grouped GEMM, 31.7% -> 50.0% came with -26%."
L129: "This budget locates changes that keep bytes and instructions identical, such as a different wave -> tile
       assignment ... A wave-grid change on a grouped GEMM lost 26% with every memory, LDS and MFMA counter
       bit-identical."

E18's kernel (gpt-oss-20b grouped FP8 GEMM, 2 waves/SIMD) is in no repository here, and rocprofv3 1.3.5 hangs on
`import torch` on this stack (profile.md E1, reproduced 2026-11-27), so no SQ_* counter can be read. What this check
measures on kbcheck's ruler is the premise both statements rest on: that a change of the wave -> tile assignment
alone, with the same bytes and the same instructions, moves wall time. Kernel: the bf16 GEMM N 3072, K 1024 of
/shared/ab_kernels/p3A (four waves, one per SIMD, one tile per workgroup), copied unchanged as p3_base.
Arms:
  p3_base    wave w -> (w // WN, w % WN): row-major 2x2 grid (4x1 at m 1024)
  p3_remap   wave w -> (w % WM, w // WM): column-major, same tile, same loads, same MFMAs (identical code at m 1024,
             where the grid is 4x1, so that place is a second control)
  p3B_base / p3B_remap  /shared/ab_kernels/p3B (aiter's full-tile builder, 2x2 four waves at m 512, 1024) with the
             tiled MMA's wave layout row-major (n_waves, 1) as delivered, and column-major (1, m_waves). On its
             eight-wave half-tile path (m >= 2048, 2 waves/SIMD) the column-major layout gives wrong output (SNR 6 dB:
             the ping-pong groups assume row-major wave order), so p3B is timed at m 512, 1024 only.
  p3B_ht_remap  p3B's eight-wave half-tile kernel (m >= 2048: 4x2 or 2x4 waves, two waves per SIMD, the occupancy of
             E18): the waves of ping-pong group 1 take their pair partner's n-column (thread index permuted only
             where the tiled MMA and its LDS-fragment copies are sliced), so the two waves sharing a SIMD work on
             different n-columns instead of the same one; same tiles, loads, LDS traffic and instructions per wave
  p3_grid41  a 4x1 wave grid at m 2048, 4096 instead of 2x2: per-wave fragments change, so LDS reads per MFMA change
             (a wave-grid change that does NOT keep instructions identical; for contrast)
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__attribution__05_5_the_wave_cycle_budget", "page": "gemm/attribution.md",
        "statements": [125, 129]}
HERE = Path(__file__).resolve().parent
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
MS = [512, 1024, 2048, 4096, 8192, 16384]
GRID41 = {2048, 4096}
P3B = {512, 1024}
P3B_HT = {2048, 4096, 8192, 16384}


def _snr(acc):
    return min(v["snr_db"] for v in acc.values()) if isinstance(acc, dict) and all(
        isinstance(v, dict) and "snr_db" in v for v in acc.values()) else None


def run():
    task = kb.Task(kb.schema_text(GEMM, axes={"n": 3072, "k": 1024}, workloads=[{"m": m} for m in MS]))
    base = kb.load_dir(HERE / "p3_base")
    remap = kb.load_dir(HERE / "p3_remap")
    grid41 = kb.load_dir(HERE / "p3_grid41")
    bbase = kb.load_dir(HERE / "p3B_base")
    bremap = kb.load_dir(HERE / "p3B_remap")
    bht = kb.load_dir(HERE / "p3B_ht_remap")
    points, accs = [], {}
    for case in task.cases:
        m = int(case.split("=")[1])
        arms = {"base": base.run, "remap": remap.run} if m <= 8192 else {}
        if m in GRID41:
            arms["grid41"] = grid41.run
        if m in P3B:
            arms["bbase"] = bbase.run
            arms["bremap"] = bremap.run
        if m in P3B_HT:
            arms["bbase"] = bbase.run
            arms["bht"] = bht.run
        acc = {label: kb.accuracy(task, fn, case) for label, fn in arms.items()}
        accs[case] = acc
        ref = min(_snr(acc[k]) for k in ("base", "bbase") if k in acc)
        for label, a in acc.items():
            s = _snr(a)
            # bound: the delivered kernel's own SNR at this case, less 1 dB
            if ref is not None and s is not None and s < ref - 1.0:
                raise RuntimeError(f"{label} at {case}: SNR {s} dB below the delivered kernel's {ref} dB")
        if m == 2048:
            arms["base_again"] = base.run
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "n": 3072, "k": 1024, "m": m, "waves_per_simd": 1}
        if "remap" in t:
            points.append(kb.point(place, t["base"], t["remap"],
                                   labels=("wave->tile row-major (w//WN, w%WN)", "wave->tile column-major (w%WM, w//WM), same bytes and instructions"),
                                   claim=None, original=False, line=129))
        if "grid41" in t:
            points.append(kb.point(place, t["base"], t["grid41"],
                                   labels=("2x2 wave grid", "4x1 wave grid (other fragments, other LDS reads)"),
                                   claim=None, original=False, line=129))
        if "bht" in t:
            points.append(kb.point(dict(place, waves_per_simd=2, kernel="aiter half-tile ping-pong builder (p3B)"), t["bbase"], t["bht"],
                                   labels=("8 waves, SIMD partners on the same n-column (delivered)", "8 waves, SIMD partners on different n-columns, same bytes and instructions"),
                                   claim=None, original=False, line=129))
        if "bremap" in t:
            points.append(kb.point(dict(place, kernel="aiter full-tile builder (p3B)"), t["bbase"], t["bremap"],
                                   labels=("tiled-MMA waves row-major (n_waves, 1)", "tiled-MMA waves column-major (1, m_waves), same bytes and instructions"),
                                   claim=None, original=False, line=129))
        if "base_again" in t:
            points.append(kb.point(place, t["base"], t["base_again"],
                                   labels=("2x2 row-major wave grid", "2x2 row-major wave grid, second label"),
                                   control=True, line=129))
    return {"points": points, "accuracy": accs,
            "finding": "whether a wave->tile remap alone (bytes and instructions identical) moves wall time on a "
                       "bf16 GEMM at one and at two waves per SIMD, against a wave-grid change that changes LDS reads"}
