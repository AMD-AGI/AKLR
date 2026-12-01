"""gemm/mainloop.md §10 "Reading the ISA", line 361 (evidence E20):
"Use the ratios to spot a loop body far from its plan, not to rank changes: (field, E20) deleting 7.4% of a hot
loop's instructions, all SALU and `s_nop`, gained 0% on one A6W4 GEMM (the same edit laid A out wave-major in LDS;
LDS, VMEM-load and wait counts were unchanged)."

E20's kernel (Turbo A6W4 training GEMM) is not on this machine. The relation it states, that the scalar-unit
instruction count of a GEMM hot loop does not move its time, is measured on a delivered FlyDSL fp8 GEMM
(gemm_a8w8 n6288 k7168, c8b27d9562fb0f36) in the opposite direction: the same kernel with PAD instructions (half
`s_nop 0`, half `s_mov_b32` into a clobbered SGPR) added after every MFMA chain of its (fully unrolled) K loop.
In the ISA, pad4/pad16/pad64 add about +6%/+24%/+94% instructions to the 8-wave kernel (7604 instructions,
m > 1024) and +4.5%/+18%/+71% to the 4-wave one (2533, m <= 1024). Places: m=320 and 1024 (4-wave), m=2048 (8-wave,
one round of 250 workgroups) and m=8192 (8-wave, three rounds plus a 4-wave tail, compute-bound).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__mainloop__11_10_reading_the_isa", "page": "gemm/mainloop.md", "statements": [361]}
HERE = Path(__file__).resolve().parent
T = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a8w8_a_float8_e4m3fn_b_shuffled_n6288_k7168/c8b27d9562fb0f36.json"
ADDED = {"pad4": {"4w": 4.5, "8w": 5.9}, "pad16": {"4w": 17.7, "8w": 23.6}, "pad64": {"4w": 70.7, "8w": 94.3}}


def run():
    points = []
    ms = [320, 1024, 2048, 8192]
    task = kb.Task(kb.schema_text(T, axes={"n": 6288, "k": 7168}, workloads=[{"m": m} for m in ms]))
    base = kb.load_impl(T)
    arms = {"delivered": base}
    for v in ADDED:
        arms[v] = kb.load_dir(HERE / v)
    for case in task.cases:
        m = int(case.split("=")[1])
        kind = "4w" if m <= 1024 else "8w"
        for label, k in arms.items():
            acc = kb.accuracy(task, k.run, case)
            assert acc["out"]["snr_db"] >= 60, (case, label, acc)   # delivered is bit-exact vs baseline here
        fns = {l: k.run for l, k in arms.items()}
        if m == 2048:
            fns["delivered_again"] = base.run
        times = kb.time_kernels(task, case, fns)
        for v, add in ADDED.items():
            place = {"op": "gemm_a8w8", "n": 6288, "k": 7168, "m": m, "kernel": f"flydsl {kind}",
                     "hot_loop_instructions_added_pct": add[kind]}
            points.append(kb.point(place, times["delivered"], times[v],
                                   labels=("delivered", f"delivered + {add[kind]}% s_nop/SALU in K loop ({v})"),
                                   claim="tie", original=False, line=361))
        if m == 2048:
            points.append(kb.point({"op": "gemm_a8w8", "n": 6288, "k": 7168, "m": m, "kernel": "flydsl 8w"},
                                   times["delivered"], times["delivered_again"],
                                   labels=("delivered", "delivered (same arm)"), control=True, line=361))
    return {"points": points,
            "finding": "time of a delivered fp8 GEMM against the same kernel with s_nop/SALU padding in its K loop"}
