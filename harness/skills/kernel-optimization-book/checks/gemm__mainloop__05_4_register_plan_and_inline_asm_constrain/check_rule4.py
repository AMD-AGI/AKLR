"""gemm/mainloop.md §4, line 244 (rule 4, evidence E16):
"A loop inside the asm needs `~{scc}` in the clobbers. Without it LLVM can keep an outer loop's exit condition in SCC
across the blob. The back edge became a bare `s_cbranch_scc1` with no `s_cmp`, giving a wrong trip count and a memory
fault. Fully unrolled callers looked fine, so the bug stayed latent until a loop was rolled."

E16's kernel (Flux MXFP4 whole-loop GEMM) is not on this machine. Test kernel (rule4_src.py, HIP 7.15 clang, gfx950):
a rolled K loop (K=2048) whose body is one asm with its own 3-trip s_cmp/s_cbranch_scc1 loop around an MFMA; and the
same with a fully unrolled 8-step K loop. Arms differ only in the "scc" clobber. Readings: the fraction of outputs
exact (a fault or a hang, killed after 60 s, reads 0) and whether an s_cmp sits between the asm and the back edge."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

META = {"order": "gemm__mainloop__05_4_register_plan_and_inline_asm_constrain", "page": "gemm/mainloop.md",
        "statements": [244]}

ARMS = [
    ("no_scc_clobber", "rolled K loop, asm loop without ~{scc}", None),
    ("scc_clobber", "rolled K loop, asm loop with ~{scc}", 1.0),
    ("no_scc_clobber_unrolled", "fully unrolled K loop (8 steps), asm loop without ~{scc}", 1.0),
    ("scc_clobber_unrolled", "fully unrolled K loop (8 steps), asm loop with ~{scc}", 1.0),
]


def run():
    points, seen = [], []
    for name, structure, claimed in ARMS:
        result = common.run_variant("rule4_src", name, reps=10, timeout=60)
        built = result["built"]
        seen.append(f"{name}: {result['outcome']}, back edge {built.get('back_edge')}, "
                    f"s_cmp after asm {built.get('s_cmp_after_asm')}, wrong {result['wrong'][:1]}")
        points.append(common.wrong_point(244, {"op": "inline-asm loop (HIP microkernel)", "k": 2048, "waves": 1,
                                               "arm": structure}, result, claimed=claimed))
    points.append(common.control_point(244))
    return {"points": points, "finding": "; ".join(seen)}
