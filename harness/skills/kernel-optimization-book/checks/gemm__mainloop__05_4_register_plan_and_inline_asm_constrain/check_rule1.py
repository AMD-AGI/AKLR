"""gemm/mainloop.md §4, line 231 (rule 1, unmarked: rests on Turbo's source comment):
"A zero accumulator is a literal `src2=0`, never a VALU-zeroed register tied in. The hazard recognizer cannot see an
MFMA inside inline asm, so it cannot pad the two wait states a VALU write needs before an MFMA reads it."

Test kernel (rule1_src.py, HIP 7.15 clang, gfx950): one wave, K=2048; per K step t = mfma(A_k, B_k, zero) in one
inline asm, then c += t. Arms: literal 0 as src2; a constant zero vector tied in (the compiler zeroes it where it
likes); a zero computed by a VALU op on this step's data right before the asm, tied in; the same with `s_nop 1` as the
asm's first instruction. Readings: fraction of the 256 outputs exact per launch (20 launches), and the compiled
instructions between the VALU write and the MFMA (did the compiler pad?). Also an arm from the rule-2 sources: an
untied =&v output whose copy back into c is a VALU read right after the asm MFMA, without the asm's own s_nops."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

META = {"order": "gemm__mainloop__05_4_register_plan_and_inline_asm_constrain", "page": "gemm/mainloop.md",
        "statements": [231]}

ARMS = [
    ("rule1_src", "literal0", "literal 0 as src2", 1.0),
    ("rule1_src", "const_zero_tied", "constant zero vector tied in (\"0\"), placed by the compiler", None),
    ("rule1_src", "valu_zero_tied", "VALU-computed zero written just before the asm, tied in", None),
    ("rule1_src", "valu_zero_tied_nop1", "VALU-computed zero tied in, asm starts with s_nop 1", None),
    ("rule1_src", "valu_zero_tied_pf", "VALU-computed zero tied in, operands prefetched a step ahead", None),
    ("rule1_src", "asm_valu_zero_0ws", "zeroing v_movs inside the asm, 0 wait states before the MFMA", None),
    ("rule1_src", "asm_valu_zero_1ws", "zeroing v_movs inside the asm, s_nop 0 (1 wait state) before the MFMA", None),
    ("rule1_src", "asm_valu_zero_2ws", "zeroing v_movs inside the asm, s_nop 1 (2 wait states) before the MFMA", 1.0),
    ("rule2_src", "one_untied_amp_nopad", "asm MFMA output (=&v, untied) read by a VALU copy right after, no s_nop in the asm", None),
    ("rule2_src", "one_untied_amp", "same, the asm ends with 3x s_nop 7", None),
]


def run():
    points, seen = [], []
    for module, name, structure, claimed in ARMS:
        result = common.run_variant(module, name, reps=20)
        frac = [1 - w / result["outputs"] for w in result["wrong"]] if result["wrong"] else [0.0]
        seen.append(f"{name}: exact {min(frac):.3f}-{max(frac):.3f}")
        points.append(common.wrong_point(231, {"op": "inline-asm mfma (HIP microkernel)", "k": 2048, "waves": 1,
                                               "arm": structure}, result, claimed=claimed))
    points.append(common.control_point(231))
    return {"points": points, "finding": "; ".join(seen)}
