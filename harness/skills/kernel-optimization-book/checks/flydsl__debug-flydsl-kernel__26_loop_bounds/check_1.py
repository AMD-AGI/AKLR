"""flydsl/debug-flydsl-kernel.md, section "Loop bounds", line 386 (evidence E9):

  "`step == 0` (with `start < stop`) never terminates and hangs the GPU. `stop <= start` does not: both `range`
   forms compare signed, so the loop runs zero times *(field, E9)*. Print the bounds on the host before
   launching - it costs nothing"

E9: range(10,2,1) and range(4,-4,1) ran 0 iterations, range(-4,4,1) ran 8, with a plain range (icmp slt i32) and
with init= (icmp slt i64); step == 0 not run (runtime fx.Int32 bounds, one thread).

This is a compiler/semantics fact, not a timing. The check compiles one kernel per loop form whose bounds are
runtime fx.Int32 kernel arguments, launches it (5 launches per bounds), and reads back the iteration count and the
sum of the induction variable. It also reads the comparison predicate of the loop from the lowered LLVM IR dump.
Places beyond E9: stop == start, the most negative i32 start, an iv + step that passes INT32_MAX (the plain
form's i32 iv wraps and runs 4 times instead of 1 at (2147483631, 2147483632, 1073741825); the init= form's i64 iv
does not), a step that does not divide the span, a negative step with start > stop (no
hang possible: iv starts >= stop), step > span. step == 0 and a negative step with start < stop are NOT run: either
would hang the card (a first draft of this check ran (2, 10, -1) in the plain form: it had not ended after 3
minutes and was killed). For those the check reads the lowered LLVM IR: the loop's only test is iv < stop. Each point is kb.value; 1.0/0.0 = fact observed / not observed. No timing, no control.
"""
import os
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

META = {"order": "flydsl__debug-flydsl-kernel__26_loop_bounds", "page": "flydsl/debug-flydsl-kernel.md",
        "statements": [386]}

DUMP = tempfile.mkdtemp(prefix="kbcheck_loopbounds_")
os.environ["FLYDSL_DUMP_IR"] = "1"
os.environ["FLYDSL_DUMP_DIR"] = DUMP
os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"

import torch  # noqa: E402
import flydsl.compiler as flyc  # noqa: E402
import flydsl.expr as fx  # noqa: E402
from flydsl.expr.typing import Int32  # noqa: E402
from aiter.ops.flydsl.kernels.tensor_shim import ptr_buf_tensor  # noqa: E402


@flyc.kernel
def k_plain(o_ptr: fx.Tensor, a: Int32, b: Int32, s: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Int32)
    cnt = fx.Int32(0)
    tot = fx.Int32(0)
    for i in range(a, b, s):
        cnt = cnt + fx.Int32(1)
        tot = tot + i
    o[fx.thread_idx.x * fx.Int32(2)] = cnt
    o[fx.thread_idx.x * fx.Int32(2) + fx.Int32(1)] = tot


@flyc.kernel
def k_init(o_ptr: fx.Tensor, a: Int32, b: Int32, s: Int32):
    o = ptr_buf_tensor(o_ptr, fx.Int32)
    c0 = fx.Int32(0)
    t0 = fx.Int32(0)
    for i, state in range(a, b, s, init=[c0, t0]):
        c = state[0] + fx.Int32(1)
        t = state[1] + fx.Int32(i)
        res = yield [c, t]
    o[fx.thread_idx.x * fx.Int32(2)] = fx.Int32(res[0])
    o[fx.thread_idx.x * fx.Int32(2) + fx.Int32(1)] = fx.Int32(res[1])


def _launcher(kernel):
    @flyc.jit
    def launch(o_ptr: fx.Tensor, a: Int32, b: Int32, s: Int32, stream: fx.Stream):
        kernel(o_ptr, a, b, s).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)
    return launch


# (start, stop, step): the three of E9, then places on the other side of each edge that cannot hang
BOUNDS = [(10, 2, 1), (4, -4, 1), (-4, 4, 1),            # E9
          (5, 5, 1),                                      # stop == start
          (-2147483648, -2147483640, 1),                  # most negative i32 start: signed compare must still run 8
          (0, 10, 3), (-7, 7, 5),                         # step does not divide the span (ceil)
          (0, 3, 100),                                    # step larger than the span
          (10, 2, -1),                                    # negative step with start > stop (start < stop would not end)
          (2147483631, 2147483632, 1073741825)]           # iv + step passes INT32_MAX: 1 iteration in exact math
E9_BOUNDS = {(10, 2, 1), (4, -4, 1), (-4, 4, 1)}


def expected(a, b, s):
    """Iterations and iv sum of a loop `for (i = a; i < b; i += s)` with a signed compare (s > 0)."""
    if s <= 0:
        return (0, 0) if a >= b else None    # a >= b: zero; otherwise it would never end (not run)
    its = list(range(a, b, s))
    return len(its), (sum(its) + 2**31) % 2**32 - 2**31     # the kernel's sum is an i32 and wraps


def _origin_and_llvm(name):
    texts = {}
    for d in Path(DUMP).iterdir():
        if d.name.startswith(name):
            for f in sorted(d.iterdir()):
                texts[f.name] = f.read_text(errors="replace")
    return texts


def run():
    kb.take_gpu()
    points = []
    lines = []
    for name, kernel in (("k_plain", k_plain), ("k_init", k_init)):
        launch = _launcher(kernel)
        for (a, b, s) in BOUNDS:
            want = expected(a, b, s)
            counts, sums = [], []
            for _ in range(5):
                o = torch.full((128,), -12345, dtype=torch.int32, device="cuda")
                launch(o, a, b, s, torch.cuda.current_stream())
                torch.cuda.synchronize()
                counts.append(float(o[0].item()))
                sums.append(float(o[1].item()))
                assert bool((o.view(64, 2) == o.view(64, 2)[0]).all()), "threads disagree"
            form = "range(a,b,s) plain" if name == "k_plain" else "range(a,b,s,init=[...])"
            place = {"op": "flydsl_loop_bounds", "form": form, "start": a, "stop": b, "step": s}
            orig = (a, b, s) in E9_BOUNDS
            # kb.value takes no claimed=0 (verdict cannot format it): the expected count is in `what` and `expected`
            points.append(kb.value(place, counts, what=f"iterations, 5 launches (signed i < stop gives {want[0]})",
                                   claimed=want[0] or None, unit="iterations", tolerance_pct=0.0, line=386,
                                   original=orig, expected=want[0], matches=all(c == want[0] for c in counts)))
            points.append(kb.value(place, sums, what=f"i32 sum of induction variable (expected {want[1]})",
                                   claimed=want[1] or None, unit="value", tolerance_pct=0.0, line=386,
                                   original=orig, expected=want[1], matches=all(x == want[1] for x in sums)))
            lines.append(f"{form} ({a},{b},{s}): iters={counts[0]:g} sum={sums[0]:g} expected={want}")
            print(lines[-1])
        texts = _origin_and_llvm(name)
        allir = "\n".join(t for n, t in texts.items() if not n.endswith(".s"))
        cmps = sorted(set(re.findall(r"icmp (\w+) (i\d+)", allir)))
        print(name, "dumps:", list(texts)[:30], "icmp:", cmps)
        form = "range(a,b,s) plain" if name == "k_plain" else "range(a,b,s,init=[...])"
        place = {"op": "flydsl_loop_bounds", "form": form, "start": "runtime", "stop": "runtime", "step": "runtime"}
        cmpf = re.findall(r"arith\.cmpi (\w+), \S+, \S+ : (\w+)", allir)
        signed = any(p in ("slt", "sgt", "sle", "sge") for p, _ in cmps + cmpf)
        unsigned = any(p in ("ult", "ugt", "ule", "uge") for p, _ in cmps + cmpf)
        points.append(kb.value(place, [1.0 if signed else 0.0], what=f"signed loop compare in IR (icmp: {cmps})",
                               claimed=1.0, unit="fact", tolerance_pct=0.0, line=386, original=True))
        points.append(kb.value(place, [1.0 if unsigned else 0.0], what="any unsigned compare in IR", unit="fact",
                               line=386))
        # does the lowered loop test the step at all (a guard against step <= 0)? the loop header's only icmp
        llvm = texts.get("21_llvm_ir.ll", "")
        icmps = re.findall(r"icmp (\w+) (i\d+)", llvm)
        points.append(kb.value(place, [float(len(icmps))], what=f"icmp in final LLVM IR (no step guard if 1): "
                               f"{icmps}", unit="ops", line=386))
        nsw = bool(re.search(r"add nsw i(32|64)", llvm))
        points.append(kb.value(place, [1.0 if nsw else 0.0], what="iv add carries nsw (0 = wraps two's complement)",
                               unit="fact", line=386))
        lines.append(f"{name}: icmp={cmps} cmpi={sorted(set(cmpf))}")
    return {"points": points, "finding": " | ".join(lines)}


if __name__ == "__main__":
    import json
    print(json.dumps(run()["finding"], indent=1))
