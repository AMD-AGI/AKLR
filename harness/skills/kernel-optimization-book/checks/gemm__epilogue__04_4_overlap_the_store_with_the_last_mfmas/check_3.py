"""gemm/epilogue.md, section 4, line 178:
"The hazard recognizer cannot see asm MFMAs. Put a `sched_barrier(0)` before each store group and trailing `s_nop`s
after the last row-tile. Otherwise a VALU can read a stale accumulator: (field, E57) on a grouped fp8 weight-gradient
kernel only the last-closed row-tiles were wrong. (field, E53) A minimal HIP kernel read no stale value with one wait
state before such a read, so a passing test does not show the padding can go."

E57's kernel (grouped fp8 weight gradient, whole-loop asm) is not on this machine. The delivered bf16 GEMM
gemm_n3648_k7168 (2bdeb6dce0bd3b9b) runs its accumulators past 64 fragments as inline-asm MFMAs and pads the end of
its K loop with `s_nop 7; s_nop 7` before the epilogue's VALU reads them; at m=16384 (256x320 tile, 80 fragments a
wave, 16 of them asm) that path is live. n3648_nopad/ is the same source with only that pad removed (the
sched_barriers kept). The check compares the two outputs element for element on the same inputs, several times, and
times both arms.
"""
import sys

sys.path.insert(0, "/exp")
from pathlib import Path

import kbcheck as kb

META = {"order": "gemm__epilogue__04_4_overlap_the_store_with_the_last_mfmas", "page": "gemm/epilogue.md",
        "statements": [178]}

HERE = Path(__file__).resolve().parent
JSON = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n3648_k7168/2bdeb6dce0bd3b9b.json"


def run():
    import torch

    points, notes = [], []
    padded = kb.load_impl(JSON).run
    nopad = kb.load_dir(HERE / "n3648_nopad").run
    m = 16384
    task = kb.Task(kb.schema_text(JSON, workloads=[{"m": m}]))
    case = task.cases[0]
    place = {"op": "gemm", "n": 3648, "k": 7168, "m": m, "dtype": "bf16",
             "kernel": "gemm_n3648_k7168 tiled, 256x320, 16 asm-MFMA fragments a wave"}
    for label, fn in (("s_nop pad after the asm MFMAs (delivered)", padded), ("no s_nop pad", nopad)):
        acc = kb.accuracy(task, fn, case)["out"]
        notes.append(f"{label}: SNR {acc['snr_db']:.2f} dB against the baseline")
    wrong = []
    with kb.card():
        for rep in range(5):
            call = task.kernel_call(case)
            padded(**call)
            ref = call["out"].clone()
            call["out"].zero_()
            nopad(**call)
            torch.cuda.synchronize()
            wrong.append(float((call["out"].view(torch.int16) != ref.view(torch.int16)).sum().item()))
    points.append(kb.value(place, wrong, what="output elements that differ bitwise, no-pad against padded, 5 calls",
                           unit="elements", claimed=None, line=178))
    t = kb.time_kernels(task, case, {"pad": padded, "nopad": nopad, "pad (control)": padded})
    points.append(kb.point(place, t["pad"], t["nopad"],
                           labels=("s_nop pad after the asm MFMAs (delivered)", "no s_nop pad"), line=178))
    points.append(kb.point(place, t["pad"], t["pad (control)"],
                           labels=("s_nop pad after the asm MFMAs (delivered)", "same arm (control)"),
                           control=True, line=178))
    return {"points": points, "notes": notes,
            "finding": "whether removing the post-loop s_nop pad after inline-asm MFMAs changes any output bit"}
