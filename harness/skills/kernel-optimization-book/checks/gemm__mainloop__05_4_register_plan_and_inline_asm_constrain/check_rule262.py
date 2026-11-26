"""gemm/mainloop.md §4, line 262 (evidence E43, E46):
"Without the attribute the compiler may give an inline-asm AGPR accumulator fewer AGPRs than it holds: in a HIP
kernel at `waves_per_eu=2` a 128-AGPR accumulator got 4 and ~99% of outputs were wrong; at `waves_per_eu=1` a 64-AGPR
one got its 64. Set it to the accumulator's AGPR count, and declare every AGPR the asm string names: the attribute
does not cover undeclared ones. After setting any kernel attribute, read `.agpr_count`, `.vgpr_count` and the
waves-per-eu fields from the ISA."

Test kernel (rule262_src.py, HIP 7.15 clang, gfx950), the E43 construction rebuilt here: one wave, NACC "=a"
accumulators tied in, one asm v_mfma_f32_16x16x32_bf16 each per K step (each asm ends with its own s_nops), K=1024
rolled. Axes: waves_per_eu (1, 2) and AGPRs needed (32, 64, 128); "amdgpu-agpr-alloc" absent or set to 128 by an IR
edit. And (E46) an accumulator in a[0:3] named only in the asm strings beside a compiler-allocated "=a"
accumulator, a[0:3] declared as clobbers or not, the attribute inferred or "8". Readings: fraction of outputs exact per launch (10 launches), .agpr_count from the ISA (in the point's facts)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import rule262_src  # noqa: E402
import rule262b_src  # noqa: E402

META = {"order": "gemm__mainloop__05_4_register_plan_and_inline_asm_constrain", "page": "gemm/mainloop.md",
        "statements": [262]}

CLAIMED = {"wpe1_acc16_inferred": 1.0, "wpe2_acc32_attr128": 1.0}
ORIGINAL = {"wpe1_acc16_inferred", "wpe2_acc32_inferred", "wpe2_acc32_attr128"}


def run():
    points, seen = [], []
    for name, (wpe, nacc, attr) in rule262_src.VARIANTS.items():
        result = common.run_variant("rule262_src", name, reps=10)
        built = result["built"]
        frac = [1 - w / result["outputs"] for w in result["wrong"]] if result["wrong"] else [0.0]
        seen.append(f"{name}: agpr_count {built['agpr_count']} of {4 * nacc} needed, exact {min(frac):.4f}")
        place = {"op": "inline-asm AGPR accumulators (HIP microkernel)", "waves_per_eu": wpe, "agprs_needed": 4 * nacc,
                 "amdgpu_agpr_alloc": attr or "absent", "k": 1024,
                 "arm": f"{nacc} =a accumulators tied, attribute {attr or 'absent'}"}
        points.append(common.wrong_point(262, place, result, claimed=CLAIMED.get(name), original=name in ORIGINAL))
        points.append(common.kb.value({**place, "measure": "agpr_count"}, [built["agpr_count"]],
                                      what=".agpr_count in the ISA", unit="AGPRs", line=262,
                                      claimed={"wpe2_acc32_inferred": 4, "wpe1_acc16_inferred": 64,
                                               "wpe2_acc32_attr128": 128}.get(name), tolerance_pct=0.0))
    # E46: an accumulator in a[0:3] named in the asm strings, next to a compiler-allocated "=a" accumulator
    for name, (clobber, attr) in rule262b_src.VARIANTS.items():
        declared = "declared" if name.startswith("declared") else "undeclared"
        result = common.run_variant("rule262b_src", name, reps=10)
        frac = [1 - w / result["outputs"] for w in result["wrong"]] if result["wrong"] else [0.0]
        seen.append(f"{name}: {result['built']['isa']}, exact {min(frac):.4f}")
        place = {"op": "inline-asm AGPR named in the asm string (HIP microkernel)", "waves_per_eu": "default",
                 "amdgpu_agpr_alloc": attr or "inferred", "k": 1024,
                 "arm": f"a[0:3] named in asm, {declared} as clobbers, next to a compiler-allocated =a accumulator"}
        points.append(common.wrong_point(262, place, result, claimed=1.0 if declared == "declared" else None,
                                         original=False))
    points.append(common.control_point(262))
    return {"points": points, "finding": "; ".join(seen)}
