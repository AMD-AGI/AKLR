"""flydsl/debug-flydsl-kernel.md, section "Runtime versus compile-time conditionals" (no evidence cited, both unmarked):

line 311: "**Do not write `const_expr(lane == 0)`.** Even with `known_block_size`, `gpu.thread_id("x")`, `lane`, and
`warp_id` are runtime SSA values — the compiler knows their *range*, not which lane is executing."
line 321: "**Only `@flyc.kernel` / `@flyc.jit` functions are rewritten.** A plain Python helper the kernel calls runs as
ordinary Python at trace time, so `if <runtime value>:` inside it raises `RuntimeError: cannot evaluate dynamic
'Boolean' as Python bool during tracing`. Helpers may emit branch-free code (`range_constexpr` loops, `.select()`,
masked loads/stores); a runtime `if` belongs in the decorated body."

Functional test, not a time (the statements are about what the tracer does): probe/probe.py builds a kernel of one
block x 256 threads that stores Y[tid] = 1 inside one form of conditional (Y starts at 0), each arm in its own process
with its own FLYDSL_RUNTIME_CACHE_DIR. Readings per arm: did trace/compile raise (and what), and how many of the 256
threads stored (the correct count for `lane == 0` is 4, for `warp_id == 0` 64, for `thread_id == 0` 1). Arms:
runtime `if` in the kernel body on fx values (lane, warp_id) and on raw gpu.thread_id("x"); const_expr(...) of lane
(vs fx.Int32(0) and vs 0), warp_id, gpu.lane_id(), raw gpu.thread_id("x") (== 0, != 0, == 5); with and without
known_block_size; runtime `if` in a plain helper (fx value and raw thread_id), in a @flyc.jit-decorated helper,
and a branch-free .select() helper. FlyDSL installed: 0.5.0. Timing control: a delivered FlyDSL GEMM under two labels.
"""
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__debug-flydsl-kernel__20_runtime_versus_compile_time_conditionals",
        "page": "flydsl/debug-flydsl-kernel.md", "statements": [311, 321]}
HERE = os.path.dirname(os.path.abspath(__file__))
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"

# arm -> (line, form, correct lanes for the condition, what the page predicts: "raise" or the lane count)
ARMS = {
    "rt_if_lane":          (311, "runtime if lane == fx.Int32(0) in kernel body", 4, 4),
    "rt_if_lane_nokbs":    (311, "runtime if lane == fx.Int32(0), no known_block_size", 4, 4),
    "rt_if_warp":          (311, "runtime if warp_id == fx.Int32(0) in kernel body", 64, 64),
    "rt_if_tid_raw":       (311, "runtime if gpu.thread_id('x') == 0 in kernel body", 1, 1),
    "const_lane_dsl":      (311, "const_expr(lane == fx.Int32(0))", 4, "raise"),
    "const_lane_dsl_nokbs": (311, "const_expr(lane == fx.Int32(0)), no known_block_size", 4, "raise"),
    "const_lane_int":      (311, "const_expr(lane == 0)", 4, "raise"),
    "const_warp":          (311, "const_expr(warp_id == 0)", 64, "raise"),
    "const_lane_id":       (311, "const_expr(gpu.lane_id() == 0)", 4, "raise"),
    "const_tid_raw":       (311, "const_expr(gpu.thread_id('x') == 0)", 1, "raise"),
    "const_tid_raw_nokbs": (311, "const_expr(gpu.thread_id('x') == 0), no known_block_size", 1, "raise"),
    "const_tid_raw_ne":    (311, "const_expr(gpu.thread_id('x') != 0)", 255, "raise"),
    "const_tid_raw_eq5":   (311, "const_expr(gpu.thread_id('x') == 5)", 1, "raise"),
    "helper_if":           (321, "runtime if lane == fx.Int32(0) in a plain helper", 4, "raise"),
    "helper_if_raw":       (321, "runtime if gpu.thread_id('x') == 0 in a plain helper", 1, "raise"),
    "helper_jit_if":       (321, "runtime if lane == fx.Int32(0) in a @flyc.jit helper", 4, 4),
    "helper_select":       (321, "(lane == fx.Int32(0)).select(1, 0) in a plain helper", 4, 4),
}


def _probe(arm):
    env = dict(os.environ, FLYDSL_RUNTIME_CACHE_DIR=tempfile.mkdtemp(prefix="kb20_"))
    with kb.quiet():
        proc = subprocess.run([sys.executable, "-I", os.path.join(HERE, "probe", "probe.py"), arm],
                              capture_output=True, text=True, timeout=180, env=env)
    lines = [l for l in proc.stdout.splitlines() if l.startswith("{")]
    if not lines:
        raise RuntimeError(f"{arm}: rc={proc.returncode} {proc.stderr[-2000:]}")
    return json.loads(lines[-1])


def run():
    kb.take_gpu()
    points, rows = [], []
    for arm, (line, form, correct, predicted) in ARMS.items():
        r = _probe(arm)
        rows.append(r)
        place = {"op": "flydsl_conditional_probe", "arm": arm, "form": form, "threads": 256,
                 "known_block_size": not arm.endswith("_nokbs")}
        points.append(kb.value(place, [float(r["raised"])], what="trace raised (1) or not (0)",
                               claimed=1.0 if predicted == "raise" else None, unit="count", tolerance_pct=0.0,
                               line=line, error=r.get("error_type"), message=r.get("error"),
                               original=arm in ("const_lane_int", "helper_if")))
        if not r["raised"]:
            points.append(kb.value(place, [float(r["lanes_stored"])],
                                   what=f"threads that took the branch of 256 (correct: {correct})",
                                   claimed=float(correct), unit="count", tolerance_pct=0.0, line=line,
                                   lanes=r["lanes"]))
    task = kb.Task(kb.schema_text(GEMM, axes={"n": 1024, "k": 7168}, workloads=[{"m": 64}]))
    gemm = kb.load_impl(GEMM)
    case = task.cases[0]
    t = kb.time_kernels(task, case, {"gemm_a": gemm.run, "gemm_b": gemm.run})
    points.append(kb.point({"op": "gemm", "n": 1024, "k": 7168, "m": 64}, t["gemm_a"], t["gemm_b"],
                           labels=("delivered flydsl gemm", "same kernel, second label"), control=True,
                           line=311))
    by = {r["arm"]: r for r in rows}
    finding = ("const_expr of an fx value (lane, warp_id, gpu.lane_id()) raises RuntimeError at trace time "
               f"({sum(by[a]['raised'] for a in ARMS if a.startswith('const_') and 'raw' not in a)} of 5 arms); "
               "const_expr of raw gpu.thread_id('x') compared to an int raises nothing and takes the branch on "
               f"every thread ({by['const_tid_raw']['lanes_stored']}/256 for ==0, "
               f"{by['const_tid_raw_eq5']['lanes_stored']}/256 for ==5); a plain helper's runtime if raises on an "
               f"fx value but silently takes the branch on raw thread_id ({by['helper_if_raw']['lanes_stored']}/256); "
               f"a @flyc.jit helper's runtime if is rewritten ({by['helper_jit_if']['lanes_stored']}/256 = 4 correct).")
    return {"points": points, "rows": rows, "finding": finding}
