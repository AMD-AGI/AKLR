"""Book flydsl/gemm.md, datapath §4 Waits around LDS, line 258 (E8, E9):
"`fx.gpu.barrier()` is MLIR's `gpu.barrier`, which FlyDSL lowers to a workgroup-scope release fence, `s_barrier`
and an acquire fence. ... the release fence was an `s_waitcnt lgkmcnt(0)` before the `s_barrier` ... A bare
`s_barrier` skips that wait, and then the LDS reads it no longer waits for must stay off the slots refilled after it
(one spare ring slot): (E9) on a bf16 GEMM (N=6144, K=1536, LDS DMA rings) that was 0.7% faster at m=128 and within
0.2% at m = 16, 32 and 64."

Arms: the delivered skinny GEMM gemm_n6144_k1536/2ad128ac8ad9facc (LDS DMA rings for A and B), rebuilt from its
source with two knobs (knobs.py in each folder): the loop barrier ("fence" = gpu.barrier() as delivered, "bare" =
inline s_barrier, "lgkm" = inline s_waitcnt lgkmcnt(0); s_barrier) and SPARE ring slots per operand (issue
distance unchanged). fence_s0 is the delivered kernel (same source, K made a parameter so K=7168 can be built).
Places: m = 4, 16, 32, 64, 128 at K=1536 (the evidence's shape and the kernel's range) and m = 16, 128 at K=7168
(4.7x the K tiles, so 4.7x the loop barriers per output). Accuracy: every timed arm must equal the fence arm's SNR
against the baseline; bare_s0 (no spare slot, hazard uncovered) is checked for accuracy only.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "flydsl__gemm__20_datapath_4_waits_around_lds", "page": "flydsl/gemm.md", "statements": [258]}
HERE = Path(__file__).resolve().parent
T = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k1536/2ad128ac8ad9facc.json"
LABEL = {"fence_s0": "gpu.barrier() loop barrier (lgkmcnt(0)+s_barrier), ring depth as delivered",
         "bare_s1": "bare s_barrier loop barrier, one spare ring slot per operand",
         "lgkm_s0": "inline s_waitcnt lgkmcnt(0); s_barrier loop barrier, ring depth as delivered"}
PLACES = {1536: [4, 16, 32, 64, 128], 7168: [16, 128]}


def run():
    points = []
    arms = {v: kb.load_dir(HERE / v) for v in ("fence_s0", "bare_s1", "lgkm_s0", "bare_s0")}
    for k, ms in PLACES.items():
        task = kb.Task(kb.schema_text(T, axes={"n": 6144, "k": k}, workloads=[{"m": m} for m in ms]))
        for case in task.cases:
            m = int(case.split("=")[1])
            place = {"op": "gemm", "n": 6144, "k": k, "m": m, "kernel": "flydsl skinny DMA-ring 2ad128ac"}
            snr = {v: kb.accuracy(task, a.run, case)["out"]["snr_db"] for v, a in arms.items()}
            for v in ("bare_s1", "lgkm_s0"):
                assert abs(snr[v] - snr["fence_s0"]) < 0.5, (case, k, snr)
            points.append(kb.value(place, [snr["bare_s0"]], what="SNR dB vs baseline, bare s_barrier WITHOUT spare slot "
                                   f"(fence arm: {snr['fence_s0']:.1f} dB)", unit="dB", line=258))
            kern = {v: arms[v].run for v in ("fence_s0", "bare_s1", "lgkm_s0")}
            control = k == 1536 and m == 128
            if control:
                kern["fence_s0_again"] = arms["fence_s0"].run
            t = kb.time_kernels(task, case, kern)
            orig = k == 1536 and m in (16, 32, 64, 128)
            claim = ("a" if m == 128 else "tie") if orig else None
            points.append(kb.point(place, t["bare_s1"], t["fence_s0"], labels=(LABEL["bare_s1"], LABEL["fence_s0"]),
                                   claim=claim, original=orig, line=258))
            points.append(kb.point(place, t["lgkm_s0"], t["fence_s0"], labels=(LABEL["lgkm_s0"], LABEL["fence_s0"]),
                                   claim="tie", original=False, line=258))
            if control:
                points.append(kb.point(place, t["fence_s0"], t["fence_s0_again"],
                                       labels=(LABEL["fence_s0"], LABEL["fence_s0"] + " (again)"),
                                       control=True, line=258))
    return {"points": points, "finding": "bare s_barrier + spare slot vs gpu.barrier() on the n6144 DMA-ring GEMM, "
            "K=1536 and 7168; see verdict lines"}
