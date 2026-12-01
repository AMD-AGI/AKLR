"""gemm/mainloop.md section 2, "The 8-wave pipeline (FP8 `_compile_dense_nt`)": timing of two main-loop knobs.

line 127: "The end-of-iteration drain is a correctness knob, not a tuning knob. `nt_vmcnt=3` ... N=3 gave
bitwise-repeatable output at <=1.1% cost, N>=4 raced, N<3 was slower (E5). ... a drain at or above the loop's own
`wait_barrier` count is a no-op ... only N=0-1 cost measurable time (E48)."
lines 134/139/142: "`s_setprio(1)` ... `s_setprio(0)` around each MFMA cluster ... Race it; do not port it (E6-E9).
Nor remove it unraced: on an 8-wave bf16 pipe at two waves per SIMD (N=7168, K=512), dropping the per-cluster
`s_setprio` it came with cost 2.9% at m=2048 and 2.0% at m=4096 (E32)."

Turbo's kernel is not on this machine; aiter's gemm_a8w8_8wave.py is its port (same 8 LDS buffers, c00..c11 clusters,
s_setprio + s_barrier per cluster, wait_barrier(2nA+nB)) without the end-of-iteration drain. w8/ wraps it with the
knobs (w8/gemm8w_knobs.py). Every arm is checked bitwise against the shipped kernel's output before it is timed.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path

import torch

import kbcheck as kb

META = {"order": "gemm__mainloop__03_2_the_8_wave_pipeline_fp8_compile_dense_", "page": "gemm/mainloop.md",
        "statements": [127, 134, 139, 142]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a8w8_a_float8_e4m3fn_b_shuffled_n6288_k7168/c8b27d9562fb0f36.json"
HERE = Path(__file__).resolve().parent


def _checked(task, case, arms):
    """Each arm's output bitwise equal to the first arm's (aiter's kernel as shipped) on the same call."""
    call = task.kernel_call(case)
    ref = None
    for label, run in arms.items():
        out = call["out"]
        out.zero_()
        run(**call)
        torch.cuda.synchronize()
        if ref is None:
            ref = out.clone()
            acc = kb.accuracy(task, run, case)["out"]
            assert acc["snr_db"] > 30, (case, label, acc)
        else:
            assert torch.equal(out, ref), (case, label, "differs from the shipped kernel")


def run():
    w8 = kb.load_dir(HERE / "w8")
    points = []

    # --- s_setprio per cluster: shipped (s_setprio + barrier) against barrier only -------------------------------
    # axes: tiles against 256 CUs (m, n), K steps per tile (k), waves per SIMD = 2 (aiter's waves_per_eu=2)
    prio_places = [  # (n, k, m, claim of line 142: E32 was 8-wave bf16 N=7168 K=512)
        (7168, 512, 2048, "a"), (7168, 512, 4096, "a"), (7168, 512, 1024, None),
        (6288, 7168, 2048, None), (6288, 7168, 8192, None), (4096, 2048, 4096, None),
    ]
    for n, k, m, claim in prio_places:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        arms = {"prio": w8.make_run(), "noprio": w8.make_run(set_prio=False)}
        _checked(task, case, arms)
        if (n, k, m) == (7168, 512, 2048):
            arms["prio_again"] = arms["prio"]
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm_a8w8", "n": n, "k": k, "m": m, "tile": "256x256", "waves_per_simd": 2,
                 "tiles": -(-m // 256) * -(-n // 256), "k_steps": k // 128}
        points.append(kb.point(place, t["prio"], t["noprio"], line=142, claim=claim, original=False,
                               labels=("s_setprio(1)/(0) + barrier per MFMA cluster (aiter 8-wave)",
                                       "barrier per MFMA cluster, no s_setprio")))
        if "prio_again" in t:
            points.append(kb.point(place, t["prio"], t["prio_again"], line=142, control=True,
                                   labels=("aiter 8-wave", "aiter 8-wave, same arm again")))

    # --- end-of-iteration drain: vmcnt(3) (Turbo's nt_vmcnt) against none / 0 / 1 / at the loop's wait count -----
    # E48's places: 4096x4096x2048 and 8192x3072x1536 at BLOCK_M=256 (loop wait vmcnt(6)), 4096x4096x2048 at
    # BLOCK_M=128 (loop wait vmcnt(4))
    for n, k, m, bm, original in ((4096, 2048, 4096, 256, True), (3072, 1536, 8192, 256, True),
                                  (4096, 2048, 4096, 128, True), (6288, 7168, 2048, 256, False)):
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        loop_wait = 2 * (bm // 128) + 2
        arms = {"none": w8.make_run(block_m=bm), "d3": w8.make_run(block_m=bm, drain=3),
                "d0": w8.make_run(block_m=bm, drain=0), "d1": w8.make_run(block_m=bm, drain=1),
                "dwait": w8.make_run(block_m=bm, drain=loop_wait)}
        _checked(task, case, arms)
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm_a8w8", "n": n, "k": k, "m": m, "tile": f"{bm}x256", "waves_per_simd": 2,
                 "tiles": -(-m // bm) * -(-n // 256), "k_steps": k // 128, "loop_wait_vmcnt": loop_wait}
        d3 = "end-of-iteration s_waitcnt vmcnt(3)"
        points.append(kb.point(place, t["d3"], t["d0"], line=127, claim="a", original=original,
                               labels=(d3, "end-of-iteration s_waitcnt vmcnt(0)")))
        points.append(kb.point(place, t["d3"], t["d1"], line=127, claim="a" if bm == 128 else None,
                               original=original, labels=(d3, "end-of-iteration s_waitcnt vmcnt(1)")))
        points.append(kb.point(place, t["d3"], t["none"], line=127, claim="tie", original=original,
                               labels=(d3, "no end-of-iteration drain (aiter 8-wave)")))
        points.append(kb.point(place, t["none"], t["dwait"], line=127, claim="tie", original=original,
                               labels=("no end-of-iteration drain (aiter 8-wave)",
                                       f"end-of-iteration vmcnt({loop_wait}) = the loop's wait count")))
    return {"points": points,
            "finding": "per-cluster s_setprio and the end-of-iteration vmcnt drain of aiter's port of Turbo's 8-wave "
                       "fp8 loop, timed against their removal; see the per-place lines"}
