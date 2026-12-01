"""gemm/mainloop.md section 2, lines 139 and 142 (s_setprio on 8-wave loops at two waves per SIMD):
"(E6-E9) Added alone to three other loops at two waves per SIMD it did not pay ... Race it; do not port it."
"(E32) Nor remove it unraced: on an 8-wave bf16 pipe at two waves per SIMD (N=7168, K=512), dropping the per-cluster
`s_setprio` it came with cost 2.9% at m=2048 and 2.0% at m=4096 ... Priority added to four other bf16 kernels at m
256-4096 read 0.2-4% slower or within noise."

E6-E9's and E32's kernels (tuning-run variants) are not on this machine with a priority knob. The delivered bf16 GEMM
n1280 k7168 (67a621bfd7700a60, E10's kernel) runs an 8-wave (2x4) streaming loop at two waves per SIMD on its
192x256x64 row and wraps the MFMA clusters of the first of its two k-substeps in s_setprio. n1280/kernel.py is that
source with one change: PRIO chooses "first" (as delivered), "none" (removed) or "all" (added on the other substep).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path

import torch

import kbcheck as kb

META = {"order": "gemm__mainloop__03_2_the_8_wave_pipeline_fp8_compile_dense_", "page": "gemm/mainloop.md",
        "statements": [139, 142]}
IMPL = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1280_k7168/67a621bfd7700a60.json"
HERE = Path(__file__).resolve().parent
# the delivered row for 4096 < m <= 12288 (192x256x64, 2 stages, A 3-deep, 2x4 waves)
ROW = (192, 256, 64, 2, 1, 2, 4, False, 8, False, 0, 0, 0, "a", ((0, 0), (0, 1), (1, 1), (1, 2)))


def _arm(prio, m):
    mod = kb.load_dir(HERE / "n1280")
    mod.PRIO = prio
    launch, ws_elems = mod._make_launch(m, ROW)

    def run(*, a, b, trans_b, bias, out_dtype, out):
        ws = torch.empty(ws_elems, dtype=torch.float32, device=a.device) if ws_elems else out
        launch(a, b, out, ws)
    return run


def run():
    points = []
    for m in (9397, 2732, 16384):
        task = kb.Task(kb.schema_text(IMPL, workloads=[{"m": m}]))
        case = task.cases[0]
        arms = {p: _arm(p, m) for p in ("first", "none", "all")}
        call = task.kernel_call(case)
        ref = None
        for label, r in arms.items():
            acc = kb.accuracy(task, r, case)["out"]
            assert acc["snr_db"] > 40, (m, label, acc)
            with kb.card():
                r(**call)
                torch.cuda.synchronize()
            if ref is None:
                ref = call["out"].clone()
            else:
                assert torch.equal(ref, call["out"]), (m, label)
        if m == 9397:
            arms["first_again"] = arms["first"]
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "n": 1280, "k": 7168, "m": m, "dtype": "bf16", "tile": "192x256x64",
                 "waves_per_simd": 2, "tiles": -(-m // 192) * 5, "k_steps": 112}
        first = "s_setprio around the MFMA clusters of k-substep 0 of 2 (delivered)"
        points.append(kb.point(place, t["first"], t["none"], line=142, claim="a",
                               labels=(first, "no s_setprio")))
        points.append(kb.point(place, t["first"], t["all"], line=139, claim="a",
                               labels=(first, "s_setprio around every MFMA cluster (both k-substeps)")))
        if "first_again" in t:
            points.append(kb.point(place, t["first"], t["first_again"], line=142, control=True,
                                   labels=(first, first + ", same arm again")))
    return {"points": points, "finding": "s_setprio placement in the delivered 8-wave bf16 n1280 loop"}
