"""gemm/autotune.md §2, line 83: "Pure tile-order changes are safe to add. A bijection on tile ids cannot change the
result, so a swizzle candidate needs no correctness re-check (FP4:3186-3187)." Unmarked.

Measured on the delivered FlyDSL a8w8 GEMM's 8-wave 256x256 arm (gemm_a8w8 n6288 k7168, its builder copied here),
xcd_swizzle 0 (launch order), 1, 4, 8 (the delivered choice), 16, at m = 2048 (200 tiles < 256 CUs), 4096, 8192
(800 tiles): (a) every variant's output against swizzle 8's, element by element (max |diff|, count of differing
elements); (b) the time of each against swizzle 8 on AKLR's ruler, to read how big a pure tile-order gain is next to
the 0.5% swizzle margin of line 74.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb
import torch

HERE = Path(__file__).resolve().parent
META = {"order": "gemm__autotune__02_2_never_regress_the_incumbent_first_chal", "page": "gemm/autotune.md",
        "statements": [83, 74]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a8w8_a_float8_e4m3fn_b_shuffled_n6288_k7168/c8b27d9562fb0f36.json"
SWZ = (0, 1, 4, 16)


def run():
    mod = kb.load_dir(HERE / "a8w8", entry="swz.py")
    arms = {s: mod.make(s) for s in (8,) + SWZ}
    points, notes = [], []
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 6288, "k": 7168}, workloads=[{"m": m} for m in (2048, 4096, 8192)]))
    for case in task.cases:
        m = int(case.split("=")[1])
        place = {"op": "gemm_a8w8", "n": 6288, "k": 7168, "m": m}
        notes.append(f"{case} swizzle 8 accuracy vs baseline {kb.accuracy(task, arms[8], case)}")
        call = task.kernel_call(case)
        outs = {}
        for s, fn in arms.items():
            call["out"].fill_(float("nan"))
            fn(**call)
            torch.cuda.synchronize()
            outs[s] = call["out"].clone()
        for s in SWZ:
            diff = (outs[s].float() - outs[8].float()).abs()
            differing = int((outs[s].view(torch.int16) != outs[8].view(torch.int16)).sum())
            points.append(kb.value(dict(place, arm=f"xcd_swizzle {s} vs 8"), [differing],
                                   what="output elements not bitwise equal to xcd_swizzle 8's", unit="count",
                                   line=83, max_abs_diff=float(diff.max())))
        t = kb.time_kernels(task, case, {f"xcd_swizzle {s}": fn for s, fn in arms.items()} |
                            {"xcd_swizzle 8 again": arms[8]})
        for s in SWZ:
            points.append(kb.point(dict(place, arm=f"xcd_swizzle {s}"), t["xcd_swizzle 8"], t[f"xcd_swizzle {s}"],
                                   labels=("8-wave 256x256, xcd_swizzle 8", f"8-wave 256x256, xcd_swizzle {s}"),
                                   line=74))
        points.append(kb.point(dict(place, arm="control"), t["xcd_swizzle 8"], t["xcd_swizzle 8 again"],
                               labels=("xcd_swizzle 8", "xcd_swizzle 8 again"), control=True, line=74))
    return {"points": points, "notes": notes,
            "finding": "tile-order (xcd_swizzle) variants of one kernel: bitwise equality of outputs and time gaps"}
