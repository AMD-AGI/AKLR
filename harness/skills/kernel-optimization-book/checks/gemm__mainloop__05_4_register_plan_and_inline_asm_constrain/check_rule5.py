"""gemm/mainloop.md §4, line 248 (rule 5, evidence E42):
"Waits that order an intrinsic DMA must be side-effecting asm (`has_side_effects=True`, as Turbo's `wait_barrier`) or
carry `~{memory}`: a wait with neither was scheduled after the LDS read it guarded."

Test kernel (rule5_src.py, HIP 7.15 clang, gfx950), the E42 construction rebuilt here: 4 waves DMA one dword per lane
into LDS (global_load_lds_dword), asm `s_waitcnt vmcnt(0); s_barrier`, then a compiler-visible LDS read of the next
wave's share; 2048 workgroups. The asm call's sideeffect flag and ~{memory} clobber are edited in the LLVM IR. Readings:
fraction of outputs exact per launch (20 launches) and the compiled order of DMA, barrier and ds_read."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

META = {"order": "gemm__mainloop__05_4_register_plan_and_inline_asm_constrain", "page": "gemm/mainloop.md",
        "statements": [248]}

ARMS = [
    ("sideeffect_and_memory", "wait asm sideeffect + ~{memory}", 1.0, True),
    ("sideeffect_only", "wait asm sideeffect, no ~{memory} (Turbo wait_barrier)", 1.0, True),
    ("memory_only", "wait asm not sideeffect, ~{memory}", 1.0, True),
    ("neither", "wait asm neither sideeffect nor ~{memory}", None, True),
]


def run():
    points, seen = [], []
    for name, structure, claimed, original in ARMS:
        result = common.run_variant("rule5_src", name, reps=20)
        built = result["built"]
        seen.append(f"{name}: order {built['order']}, wrong per launch {min(result['wrong'] or [-1])}-"
                    f"{max(result['wrong'] or [-1])} of {result['outputs']}")
        points.append(common.wrong_point(248, {"op": "LDS DMA + asm wait (HIP microkernel)", "waves": 4,
                                               "workgroups": 2048, "arm": structure}, result, claimed=claimed,
                                         original=original))
    points.append(common.control_point(248))
    return {"points": points, "finding": "; ".join(seen)}
