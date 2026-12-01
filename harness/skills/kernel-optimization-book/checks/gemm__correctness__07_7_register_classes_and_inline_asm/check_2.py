"""gemm/correctness.md section 7, line 216 (E21), at its original kernel:

"The reverse too: asm that *reads* an MFMA destination loses the compiler's s_nop. A drop in s_nop count after
moving code into asm is a red flag, not a saving. On a split-K GEMM an inline-asm v_max3_f32 that read the
accumulators right after the main loop got no wait states and about 1.5% of the outputs came out wrong, by exact
powers of two; written as math.absf and arith.maxnumf, the compiler emitted the same v_max3_f32 with its wait
states (seen once)."

Arms: the delivered FlyDSL split-K bf16 GEMM n6144 k16384 (83ba6c53658c6b24, its pack's max |x| written as
math.absf + arith.MaxNumFOp) and the same source with that max written as inline asm v_max3_f32 + v_max_f32_e64
(splitk_asm_max/kernel.py, the only change). Both run on the same input tensors; the delivered kernel is bitwise
deterministic (its contract says so), so any output that differs is the asm variant's error. The ISA FlyDSL
dumps for each build gives the instructions between the last MFMA and the first v_max3_f32.
"""
import os
import re
import shutil
import tempfile
from pathlib import Path

DUMP = Path(tempfile.mkdtemp(prefix="kbcheck_isa_"))
os.environ["FLYDSL_DEBUG_DUMP_ASM"] = "1"
os.environ["FLYDSL_DUMP_IR"] = "1"
os.environ["FLYDSL_DUMP_DIR"] = str(DUMP)
os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"

import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__correctness__07_7_register_classes_and_inline_asm", "page": "gemm/correctness.md",
        "statements": [216]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k16384/83ba6c53658c6b24.json"
MS = [256, 512]  # the m the FlyDSL kernel serves; it hands m >= 1024 to hipBLASLt
# the schedule axis: the delivered shift table runs m=512's second wave group half a K step behind, m=256 not;
# the flipped variants swap that (only _SHIFT differs)
SCHEDULES = {256: ("splitk_ops_max_shiftall", "splitk_asm_max_shiftall"),
             512: ("splitk_ops_max_noshift", "splitk_asm_max_noshift")}


def _regs(text):
    """Arch VGPR numbers an operand list names (v7, |v7|, v[4:7])."""
    out = set()
    for a, b in re.findall(r"\bv\[(\d+):(\d+)\]", text):
        out |= set(range(int(a), int(b) + 1))
    out |= {int(x) for x in re.findall(r"\bv(\d+)\b", text)}
    return out


def _isa_gap():
    """Wait states (an instruction is one, s_nop n is n + 1) between the first v_max3_f32 and the latest MFMA
    before it that writes a register it reads, in the ISA of the build just dumped; None when no dump."""
    files = sorted(DUMP.glob("*/22_final_isa.s"), key=lambda p: p.stat().st_mtime)
    if not files:
        return None
    lines = [l.strip() for l in files[-1].read_text().splitlines()
             if l.strip() and not l.strip().startswith((";", ".")) and not l.strip().endswith(":")]
    for f in files:
        shutil.rmtree(f.parent, ignore_errors=True)
    first = next(i for i, l in enumerate(lines) if l.startswith("v_max3_f32"))
    reads = _regs(lines[first].split(",", 1)[1])
    writer = max((i for i in range(first) if lines[i].startswith("v_mfma")
                  and _regs(lines[i].split()[1].rstrip(",")) & reads), default=None)
    if writer is None:
        return None
    gap = 0
    for l in lines[writer + 1:first]:
        m = re.match(r"s_nop (\d+)", l)
        gap += int(m.group(1)) + 1 if m else 1
    return gap


def run():
    import torch

    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 6144, "k": 16384}, workloads=[{"m": m} for m in MS]))
    delivered = (kb.load_impl(TEMPLATE), kb.load_dir(HERE / "splitk_asm_max"))
    flipped = {m: (kb.load_dir(HERE / o), kb.load_dir(HERE / a)) for m, (o, a) in SCHEDULES.items()}
    points = []
    for case, shifted in [(c, f) for c in task.cases for f in (False, True)]:
        m = int(case.split("=")[1])
        ops, asm = flipped[m] if shifted else delivered
        half_step = (m == 512) != shifted
        place = {"op": "gemm", "n": 6144, "k": 16384, "m": m, "kernel": "flydsl_splitk_83ba6c53",
                 "second_wave_group_half_step_behind": half_step}
        call = task.kernel_call(case)
        with kb.card():
            reference = task.contract.baseline.baseline(**task.api_call(case))
            ref = (reference["out"] if hasattr(reference, "keys") else reference).float()
            ops.run(**call)
            torch.cuda.synchronize()
            gap_ops = _isa_gap()
            out_ops = call["out"].clone()
            ops.run(**call)
            torch.cuda.synchronize()
            out_ops2 = call["out"].clone()
            call["out"].fill_(0)
            asm.run(**call)
            torch.cuda.synchronize()
            gap_asm = _isa_gap()
            out_asm = call["out"].clone()
        a, o = out_asm.float(), out_ops.float()
        wrong = a != o
        share = 100.0 * float(wrong.sum()) / wrong.numel()
        ratio = (a[wrong] / o[wrong]).abs()
        pow2 = ratio[(ratio > 0) & torch.isfinite(ratio)]
        exact = float((torch.frexp(pow2)[0] == 0.5).sum()) if pow2.numel() else 0.0
        pow2_share = 100.0 * exact / max(int(wrong.sum()), 1)
        diff = (a[wrong] - o[wrong]).abs()
        dexact = float((torch.frexp(diff[diff > 0])[0] == 0.5).sum())
        dpow2_share = 100.0 * dexact / max(int(wrong.sum()), 1)
        snr = lambda x: 10 * torch.log10((ref * ref).sum() / ((x - ref) ** 2).sum().clamp_min(1e-30)).item()
        control = 100.0 * float((out_ops2 != out_ops).sum()) / out_ops.numel()
        points.append(kb.value({**place, "form": "plain_absf_maxnumf", "measure": "outputs_differing_between_runs"},
                               [control], unit="%", line=216, control=True,
                               what="share of outputs differing between two calls of the delivered kernel"))
        points.append(kb.value({**place, "form": "inline_asm_v_max3", "measure": "wrong_share"}, [share], unit="%",
                               line=216, claimed=1.5, original=not shifted,
                               what="share of outputs differing bitwise from the delivered (plain-ops) kernel"))
        points.append(kb.value({**place, "form": "inline_asm_v_max3", "measure": "wrong_by_power_of_two"},
                               [pow2_share], unit="%", line=216,
                               what="share of the wrong outputs that are the right one times a power of two"))
        points.append(kb.value({**place, "form": "inline_asm_v_max3", "measure": "wrong_off_by_power_of_two"},
                               [dpow2_share], unit="%", line=216,
                               what="share of the wrong outputs whose difference from the right one is a power of two"))
        for form, out in (("inline_asm_v_max3", a), ("plain_absf_maxnumf", o)):
            points.append(kb.value({**place, "form": form, "measure": "snr"}, [snr(out)], unit="dB", line=216,
                                   what="SNR against the baseline (hipBLASLt)"))
        for form, gap in (("inline_asm_v_max3", gap_asm), ("plain_absf_maxnumf", gap_ops)):
            if gap is not None:
                points.append(kb.value({**place, "form": form, "measure": "isa_gap"}, [float(gap)], unit="count",
                                       line=216, what="wait states (instructions and s_nop) between the MFMA writing a register it reads "
                                       "and the first v_max3_f32 in the ISA"))
    return {"points": points, "finding": "the asm v_max3 variant of the delivered split-K GEMM is wrong where the "
            "schedule puts the max right after the last MFMA, bitwise right where other code sits in between"}
