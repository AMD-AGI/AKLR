"""gemm/autotune.md §2 "Never regress: the incumbent first, challengers win by a margin" -- race timing on hipBLASLt.

Line 74 (E15, E17): "With the race's fixed candidate order and minimum over 8 reps (FP4:3261-3273), one replay on one
MXFP4 shape gave the first-listed candidate a 2.3-2.4% discount; an A-vs-A replay of the same timing on hipBLASLt bf16
and fp8 GEMMs found at most 0.4%, with single races from -2.4% to +2.1% (E17)".
Line 85 (E2): "Every extra candidate is another draw from the race's noise. Add the margin before widening the list."
Line 95 (E4, E18): "in an A-vs-A race of one bf16 GEMM timed that way [base first in its own window] after idle, the
candidate cleared a 1.5% margin in 5 of 12 races; a palindrome in one window, or 6 s of load right before the race,
removed it (E18)".  Line 106 (E5): the palindrome race is stable.

Places: E18's torch.mm bf16 4096^3 (6 s idle before each race, as E18), E17's bf16 8192x4096x4096 and fp8
32768x2880x5120 (per-tensor scaled, torch._scaled_mm). The race ruler (CUDA events, warm cache, back-to-back) is
built in races.py and run inside kbcheck's card and quiet blocks. Turbo's MXFP4 GEMM is not on this machine.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import races  # noqa: E402

META = {"order": "gemm__autotune__02_2_never_regress_the_incumbent_first_chal", "page": "gemm/autotune.md",
        "statements": [74, 85, 95, 106]}
RACES = 4


def run():
    clock = kb.Task(kb.schema_text(races.GEMM, axes={"n": 1024, "k": 7168}, workloads=[{"m": 64}]))
    points = []
    points += races.run_place({"op": "gemm", "lib": "hipblaslt", "dtype": "bf16", "m": 4096, "n": 4096, "k": 4096},
                              races.hipblaslt_bf16(4096, 4096, 4096), races=RACES, idle_s=6.0,
                              original_window=True, clock_task=clock)
    points += races.run_place({"op": "gemm", "lib": "hipblaslt", "dtype": "bf16", "m": 8192, "n": 4096, "k": 4096},
                              races.hipblaslt_bf16(8192, 4096, 4096), races=RACES, idle_s=4.0, original_fixed=True)
    points += races.run_place({"op": "gemm", "lib": "hipblaslt", "dtype": "fp8", "m": 32768, "n": 2880, "k": 5120},
                              races.hipblaslt_fp8(32768, 2880, 5120), races=RACES, idle_s=4.0, original_fixed=True)
    return {"points": points, "finding": "A-vs-A replays of three race timings on hipBLASLt GEMMs"}
