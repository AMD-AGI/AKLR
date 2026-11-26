"""gemm/mainloop.md §4, line 235 (rule 2, evidence E15, E41):
"An output that lives in arch VGPRs must be early-clobber (`=&v` / `=&{v[a:b]}`). Without `&` the allocator may place
an input (a `ds_read` base, a voffset) inside the output range. The asm then overwrites it mid-loop. ... `&` and a
tied operand (`"0"`) can be combined (Turbo's `asm_mma_do` uses `"=&v,v,v,0"`) : the tied output shares its input's
register, and `&` keeps every other input ... out of it."

Test kernel (rule2_src.py, HIP 7.15 clang on gfx950): one wave, K=2048 loop of v_mfma_f32_16x16x32_bf16 in inline asm,
accumulator in arch VGPRs, small-integer bf16 inputs so the exact fp32 result is known. Arms differ only in the
constraint string; each asm carries its own s_nops before any VALU reads its output (see check_rule1 for why). The
reading is outputs wrong of 256 per launch, 20 launches, plus whether the compiled MFMA has dst on srcA/srcB.
The E15 kernel (Turbo MXFP4 training GEMM) and the E41 microbenchmark are not on this machine; this is the relation
on a kernel built here."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

META = {"order": "gemm__mainloop__05_4_register_plan_and_inline_asm_constrain", "page": "gemm/mainloop.md",
        "statements": [235]}

# variant: (structure of the arm, the fraction of exact outputs the statement implies, or None: it says nothing)
ARMS = {
    "zero2late_noamp": ("two MFMAs in one asm, first reads inputs %3/%4, second %1/%2; output =v untied, no &", None),
    "zero2late_amp": ("two MFMAs in one asm, first reads inputs %3/%4, second %1/%2; output =&v", 1.0),
    "zero2_noamp": ("two MFMAs in one asm, first reads %1/%2; output =v untied, no &", None),
    "zero2_amp": ("two MFMAs in one asm, first reads %1/%2; output =&v", 1.0),
    "two_untied_noamp": ("two MFMAs, accumulator untied input; output =v, no &", None),
    "two_untied_amp": ("two MFMAs, accumulator untied input; output =&v", 1.0),
    "two_tied_noamp": ("two MFMAs, accumulator tied \"0\"; output =v, no &", None),
    "two_tied_amp": ("two MFMAs, accumulator tied \"0\"; output =&v (Turbo's =&v,v,v,0 form)", 1.0),
    "one_tied_amp": ("one MFMA, accumulator tied \"0\"; output =&v", 1.0),
    "one_untied_noamp": ("one MFMA, accumulator untied; output =v, no &", None),
}


def run():
    points, seen = [], {}
    for name, (structure, claimed) in ARMS.items():
        result = common.run_variant("rule2_src", name, reps=20)
        seen[name] = (result["outcome"], max(result["wrong"] or [-1]), result["built"]["dst_on_srcAB"])
        points.append(common.wrong_point(235, {"op": "inline-asm mfma (HIP microkernel)", "k": 2048, "waves": 1,
                                               "arm": structure}, result, claimed=claimed))
    points.append(common.control_point(235))
    finding = "; ".join(f"{n}: {o}, max wrong {w}/256, MFMAs with dst on srcA/B {d}" for n, (o, w, d) in seen.items())
    return {"points": points, "finding": finding}
