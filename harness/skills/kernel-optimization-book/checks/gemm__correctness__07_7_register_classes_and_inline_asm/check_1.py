"""gemm/correctness.md section 7, "Register classes and inline asm", on HIP probe kernels (probe/gen.py):

line 209 (E14): "asm that writes an MFMA accumulator into AGPRs hides the hazard from the compiler. gfx950 needs
  several wait states between an MFMA writing an AGPR and a v_accvgpr_read of it, more for MFMAs with more passes.
  LLVM's gfx950 hazard model inserts 8 for v_mfma_f32_16x16x32_bf16 and for fp4 v_mfma_scale_f32_16x16x128_f8f6f4,
  12 for its fp8 form, and 20 for fp8 32x32x64. [...] Put the wait states in the asm string of the tail iteration only."
line 216 (E21): "asm that *reads* an MFMA destination loses the compiler's s_nop. [...]"
line 221: "An untied asm pin ("=a,v") silently deletes the operand. [...] it emits no copy and the output is
  uninitialized."
line 223 (E30): "Moving an asm output from AGPR to arch VGPR needs & (early clobber). Without it the register
  allocator may legally place an input inside the output range. [...] & can be combined with a tied ("0" or "+")
  operand: LLVM then gives the output the tied input's register and keeps every other input out of it."

The probe: 1024 waves. A chain of 4 MFMAs (each its own A) on one accumulator written in one asm string into
AGPRs, no wait states between the chained MFMAs, W wait states after the tail one, then v_accvgpr_read of every
accumulator (in register order, and in reverse order: last-written pass first); compared bitwise with the same
chain as compiler intrinsics. LLVM's count is read from the compiled probe (intrinsic MFMA into AGPRs, then a
VALU use). Correctness readings, not times: the ruler is the count of wrong outputs over 3 launches of the probe.
"""
import sys; sys.path.insert(0, "/exp")
import importlib.util
import re
import tempfile
from pathlib import Path

import kbcheck as kb

META = {"order": "gemm__correctness__07_7_register_classes_and_inline_asm", "page": "gemm/correctness.md",
        "statements": [209, 216, 221, 223]}
HERE = Path(__file__).resolve().parent
REPEATS = 3


def _gen():
    spec = importlib.util.spec_from_file_location("probe_gen", HERE / "probe" / "gen.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run():
    gen = _gen()
    folder = Path(tempfile.mkdtemp(prefix="kbprobe_"))
    gen.build(folder)
    runs = []
    with kb.card():
        for _ in range(REPEATS):
            runs.append(gen.run(folder))
    funcs = gen.functions(folder)
    text = (folder / "probe.s").read_text()

    def fn(prefix):
        return next(L for k, L in funcs.items() if re.match(rf"_Z\d+{prefix}P", k))

    def pct(key):
        return [100.0 * r[key][0] / r[key][1] for r in runs]

    points = []
    base = {"op": "gemm", "probe": "hip_mfma_chain", "k_iterations": gen.KITER}
    for name, (_dw, nacc, _ins, _call, page) in gen.MFMA.items():
        place = {**base, "mfma": name, "accumulators": nacc}
        llvm = gen.waits_between(fn(f"llvm_{name}"), r"v_mfma", r"v_accvgpr_read")
        points.append(kb.value({**place, "measure": "llvm_hazard_model"}, [float(llvm)], unit="count", line=209,
                               what="wait states LLVM puts between the MFMA writing AGPRs and v_accvgpr_read",
                               claimed=page, tolerance_pct=0.0, original=False))
        for order in ("register_order", "reverse_order"):
            suf = "_rev" if order == "reverse_order" else ""
            safe = []
            for r in runs:
                ok = [w for w in gen.WAITS if all(r[f"asm_{name}_w{v}{suf}"][0] == 0 for v in gen.WAITS if v >= w)]
                safe.append(float(min(ok)) if ok else float("nan"))
            points.append(kb.value({**place, "measure": "hardware_min_wait_states", "read_order": order},
                                   safe, unit="count", line=209, tolerance_pct=0.0,
                                   what="fewest wait states after the tail asm MFMA with no wrong output, every larger "
                                        "count tested also right",
                                   claimed=float(llvm) if order == "reverse_order" else None))
            key = f"asm_{name}_w0{suf}"
            points.append(kb.value({**place, "measure": "wrong_share_no_wait_states", "read_order": order},
                                   pct(key), unit="%", line=209,
                                   what="share of accumulators wrong with no wait states after the tail asm MFMA"))
            lost = [100.0 * r[key][2] / max(r[key][0], 1) for r in runs]
            points.append(kb.value({**place, "measure": "wrong_equal_to_chain_without_tail", "read_order": order},
                                   lost, unit="%", line=209,
                                   what="share of the wrong accumulators equal bitwise to the chain without its tail "
                                        "MFMA (the tail's contribution lost)"))
        # line 216: the compiler's MFMA result read by inline asm vs by plain ops
        asm_w = gen.waits_between(fn(f"max_asm_{name}"), r"v_mfma", r"v_max")
        ops_w = gen.waits_between(fn(f"max_ops_{name}"), r"v_mfma", r"v_max")
        p2 = {**base, "probe": "hip_mfma_then_max_abs", "mfma": name, "accumulators": nacc}
        points.append(kb.value({**p2, "form": "inline_asm_v_max3"}, [float(asm_w)], unit="count", line=216,
                               what="wait states the compiler put between the MFMA and the asm v_max3_f32 reading it",
                               claimed=None, expected=0.0, tolerance_pct=0.0))
        points.append(kb.value({**p2, "form": "plain_fabsf_fmaxf"}, [float(ops_w)], unit="count", line=216,
                               what="wait states the compiler put between the MFMA and its own v_max reading it",
                               claimed=float(llvm), tolerance_pct=0.0))
        for form, label in (("asm", "inline_asm_v_max3"), ("asmnop", "inline_asm_v_max3_with_20_wait_states"),
                            ("ops", "plain_fabsf_fmaxf")):
            points.append(kb.value({**p2, "form": label, "measure": "wrong_share"}, pct(f"max_{form}_{name}"),
                                   unit="%", line=216, control=(form == "asmnop"),
                                   what="share of lanes whose max |acc| differs from the reference"))
    # line 221: asm pin into an AGPR, untied vs tied
    for key, form in (("pin_untied", "untied_=a_v"), ("pin_tied", "tied_=a_0"),
                      ("pin_untied_acc", "untied_=a_v_mfma_accumulator"), ("pin_tied_acc", "tied_=a_0_mfma_accumulator")):
        points.append(kb.value({"op": "gemm", "probe": "hip_agpr_pin", "form": form}, pct(key), unit="%", line=221,
                               control=key == "pin_tied", what="share of outputs wrong after the pin"))
    copies = sum("v_accvgpr_write" in l for l in fn("pin_untied"))
    points.append(kb.value({"op": "gemm", "probe": "hip_agpr_pin", "form": "untied_=a_v", "measure": "copies"},
                           [float(copies)], unit="count", line=221, claimed=None, expected=0.0, tolerance_pct=0.0,
                           what="v_accvgpr_write instructions the untied pin compiled to"))
    copies = sum("v_accvgpr_write" in l for l in fn("pin_tied"))
    points.append(kb.value({"op": "gemm", "probe": "hip_agpr_pin", "form": "tied_=a_0", "measure": "copies"},
                           [float(copies)], unit="count", line=221, what="v_accvgpr_write instructions the tied pin "
                           "compiled to"))
    # line 223: early clobber on an arch-VGPR output written before an input is read
    regs = {m.group(1): m.group(2).split() for m in re.finditer(r"; (ec_\w+) regs (.*)", text)}
    for nm in ("one_out", "four_out", "tied", "plus"):
        for amp in ("noamp", "amp"):
            tag = f"ec_{nm}_{amp}"
            r = regs[tag]
            nout = 4 if nm == "four_out" else 1
            outs, ins = set(r[:nout]), r[nout:]
            if nm == "tied":
                ins = ins[1:]  # the tied input shares the output's register by definition
            shared = float(sum(i in outs for i in ins))
            place = {"op": "gemm", "probe": "hip_early_clobber", "form": nm, "early_clobber": amp == "amp"}
            points.append(kb.value(place, pct(tag), unit="%", line=223, what="share of lanes with a wrong result",
                                   claimed=None, expected=0.0 if amp == "amp" else None, original=nm == "tied"))
            points.append(kb.value({**place, "measure": "inputs_in_output_registers"}, [shared], unit="count",
                                   line=223, claimed=None, expected=0.0 if amp == "amp" else None, tolerance_pct=0.0,
                                   what="untied inputs the allocator put in an output register"))
    return {"points": points, "finding": "asm MFMA->v_accvgpr_read needs LLVM's own count (8/8/12/12/20) when the "
            "last-written register is read first, fewer when read in register order; asm reads of compiler MFMA "
            "results get 0 wait states and are wrong; untied pins and missing & give wrong results on every lane"}
