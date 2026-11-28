"""hardware/gfx950/lookup.md, section 3 "Operands".

line 178 (E1): "OMOD is ignored when output denormals are enabled or the IEEE mode bit is set (§6.2.2): at a hipcc
  kernel's launch MODE (IEEE 1, f32 denormals on) it had no effect (field, E1)."
line 163 (unmarked): the operand limits quoted from §6.2.1/§6.1/§5.2: one SGPR per instruction (used more than once
  allowed), at most one literal and not with an SGPR, no literal in VOP3, none in SOPP/SOPK except S_SETREG_IMM32_B32;
  ADDC/SUBB/CNDMASK already read VCC.

The ruler is not a clock: it is the bits a lane writes. omod/probe.hip (hipcc at run time) runs one wave of 64 lanes
that sets MODE (s_setreg_b32 HW_REG_MODE[9:0]) or keeps the launch MODE, runs v_add_f32 with OMOD mul:2/mul:4/div:2
in VOP3 and SDWA, v_add_f16_e64 mul:2 and v_add_f64 mul:2, reads MODE back and restores it. Each lane is compared with
host references with and without the modifier (lanes where both agree are left out). Six input seeds per MODE: the
value is, per seed, the fraction of lanes that carry the modified result. MODE bits: FP_DENORM [7:4] = f32 input
[4], f32 output [5], f64/f16 input [6], output [7]; DX10_CLAMP [8]; IEEE [9].
Line 163 is checked against the toolchain only (llvm-mc -mcpu=gfx950 accepts or rejects the operand combination); the
hardware's behaviour on a hand-encoded violation is not tested.
"""
import subprocess
import sys; sys.path.insert(0, "/exp")
import tempfile
from pathlib import Path

import numpy as np

import kbcheck as kb

META = {"order": "hardware__gfx950__lookup__03_3_operands", "page": "hardware/gfx950/lookup.md",
        "statements": [163, 178]}
HERE = Path(__file__).resolve().parent
SEEDS = range(1, 7)
MODES = ["launch", "1c0", "100", "0c0", "1d0", "1e0", "1f0", "3c0", "200", "130", "330"]
GROUPS = {"f32_vop3": ["f32_vop3_mul2", "f32_vop3_mul4", "f32_vop3_div2"],
          "f32_sdwa": ["f32_sdwa_mul2", "f32_sdwa_mul4", "f32_sdwa_div2"],
          "f16_vop3": ["f16_vop3_mul2"], "f64_vop3": ["f64_vop3_mul2_hi"]}
SCALE = {"mul2": 2.0, "mul4": 4.0, "div2": 0.5}


def parse(text):
    rows = {}
    for line in text.splitlines():
        name, *vals = line.split()
        rows[name] = [int(v, 16) for v in vals]
    return rows


def classify(rows, op):
    """per lane: 'mod', 'unmod' or 'other'; lanes where the two references agree are None"""
    scale = SCALE[op.split("_")[2]]
    if op.startswith("f32"):
        a = np.array(rows["IN_a"], np.uint32).view(np.float32); b = np.array(rows["IN_b"], np.uint32).view(np.float32)
        unmod = (a + b).astype(np.float32); mod = (unmod * np.float32(scale)).astype(np.float32)
        u, m = unmod.view(np.uint32), mod.view(np.uint32)
    elif op.startswith("f16"):
        a = np.array(rows["IN_ha"], np.uint16).view(np.float16).astype(np.float64)
        b = np.array(rows["IN_hb"], np.uint16).view(np.float16).astype(np.float64)
        unmod = (a + b).astype(np.float16); mod = (unmod.astype(np.float64) * scale).astype(np.float16)
        u, m = unmod.view(np.uint16).astype(np.uint32), mod.view(np.uint16).astype(np.uint32)
    else:
        a = np.array(rows["IN_da"], np.uint64).view(np.float64); b = np.array(rows["IN_db"], np.uint64).view(np.float64)
        unmod = a + b; mod = unmod * scale
        u, m = (unmod.view(np.uint64) >> 32).astype(np.uint32), (mod.view(np.uint64) >> 32).astype(np.uint32)
    got = np.array(rows[op], np.uint32)
    return [None if uu == mm else "mod" if g == mm else "unmod" if g == uu else "other"
            for g, uu, mm in zip(got, u, m)]


def predicted_applied(mode_bits, group):
    """§6.2.2 read literally: OMOD ignored if the type's output-denormal bit or IEEE is set"""
    out_denorm = (mode_bits >> 5) & 1 if group.startswith("f32") else (mode_bits >> 7) & 1
    return not (out_denorm or (mode_bits >> 9) & 1)


ASM = [  # (what, source, the page says it is legal)
    ("one SGPR in two operands (VOP3)", "v_add_f32_e64 v0, s0, s0", True),
    ("two different SGPRs (VOP3)", "v_add_f32_e64 v0, s0, s1", False),
    ("SGPR and VCC_LO as sources (VOP3)", "v_add_f32_e64 v0, s0, vcc_lo", False),
    ("SGPR plus inline constant (VOP3)", "v_add_f32_e64 v0, s0, 1.0", True),
    ("literal in VOP2 src0", "v_add_f32 v0, 0x40490fdb, v1", True),
    ("literal in VOP3", "v_add_f32_e64 v0, 0x40490fdb, v1", False),
    ("literal in VOP3 (v_fma_f32)", "v_fma_f32 v0, 0x40490fdb, v1, v2", False),
    ("two literals in VOP2 (v_madmk-style: v_fmamk_f32 needs one)", "v_madmk_f32 v0, 0x40490fdb, 0x3f800000, v1", False),
    ("literal and SGPR in SALU (one literal, SALU may)", "s_add_u32 s0, 0x12345678, s1", True),
    ("two literals in SOP2", "s_add_u32 s0, 0x12345678, 0x9abcdef0", False),
    ("cndmask with an SGPR source besides VCC (VOP3)", "v_cndmask_b32_e64 v0, s0, v1, vcc", False),
    ("cndmask with an SGPR source besides an SGPR mask (VOP3)", "v_cndmask_b32_e64 v0, s0, v1, s[2:3]", False),
    ("addc with an SGPR source besides VCC (VOP2)", "v_addc_co_u32 v0, vcc, s0, v1, vcc", False),
    ("S_SETREG_IMM32_B32 with a 32-bit literal", "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 10), 0x1c0", True),
    ("SOPK with a 32-bit immediate (s_movk_i32)", "s_movk_i32 s0, 0x12345", False),
    ("SOPP given a 32-bit value (s_sleep 0x12345): accepted only if no literal dword is emitted", "s_sleep 0x12345", False),
    ("literal in a 64-bit VOP1 source (v_mov_b64)", "v_mov_b64 v[0:1], 0x12345678", True),
]


def assembles(source):
    proc = subprocess.run(["/opt/rocm/llvm/bin/llvm-mc", "-arch=amdgcn", "-mcpu=gfx950", "-show-encoding"],
                          input=source + "\n", capture_output=True, text=True)
    last = (proc.stdout + proc.stderr).strip().splitlines()[-1]
    nbytes = last.split("encoding: [")[1].count("0x") if "encoding: [" in last else 0
    return proc.returncode == 0 and "error" not in proc.stderr, last, nbytes


def run():
    points, log = [], []
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "probe"
        subprocess.run(["hipcc", "--offload-arch=gfx950", "-O2", "-w", "-o", str(binary), str(HERE / "omod" / "probe.hip")],
                       check=True, capture_output=True)
        outputs = {}
        with kb.card(), kb.quiet(timeout=60):
            for mode in MODES:
                outputs[mode] = [subprocess.run([str(binary), mode, str(s)], check=True, capture_output=True,
                                                text=True, timeout=60).stdout for s in SEEDS]
    for mode in MODES:
        runs = [parse(t) for t in outputs[mode]]
        seen = {r["MODE"][0] for r in runs}
        assert len(seen) == 1, seen
        bits = seen.pop()
        if mode != "launch":
            assert bits == int(mode, 16), (mode, hex(bits))
        for group, ops in GROUPS.items():
            fractions, others, lanes = [], 0, 0
            for rows in runs:
                c = [x for op in ops for x in classify(rows, op) if x is not None]
                others += c.count("other"); lanes += len(c)
                fractions.append(c.count("mod") / len(c))
            pred = predicted_applied(bits, group)
            place = {"op": "v_add omod", "mode": f"0x{bits:03x}", "set_by": "launch" if mode == "launch" else "s_setreg",
                     "ieee": (bits >> 9) & 1, "f32_denorm_in": (bits >> 4) & 1, "f32_denorm_out": (bits >> 5) & 1,
                     "f64f16_denorm_out": (bits >> 7) & 1, "dx10_clamp": (bits >> 8) & 1, "encoding": group}
            points.append(kb.value(place, fractions, what=f"fraction of {lanes // len(runs)} lanes a seed with OMOD applied "
                                   f"({others} lanes neither result)", unit="fraction",
                                   claimed=1.0 if pred else None, tolerance_pct=1.0,
                                   original=(mode in ("launch", "1c0") and group.startswith("f32")), line=178,
                                   predicted="applied" if pred else "ignored"))
            log.append((mode, group, sum(fractions) / len(fractions), pred))
    for what, source, legal in ASM:
        ok, last, nbytes = assembles(source)
        place = {"op": "llvm-mc gfx950 operand rule", "case": what, "source": source,
                 "page_says": "legal" if legal else "illegal"}
        points.append(kb.value(place, [float(nbytes)], what="bytes of the encoding (8 or more: a literal dword "
                               "or a 64-bit format follows)", unit="bytes", line=163))
        points.append(kb.value(place, [1.0 if ok else 0.0],
                               what="assembler accepts (1) or rejects (0)", unit="flag",
                               claimed=1.0 if legal else None, tolerance_pct=0.0, line=163, message=last[:200]))
    wrong = [(m, g, f, p) for m, g, f, p in log if (f > 0.99) != p or 0.01 < f < 0.99]
    return {"points": points,
            "finding": f"OMOD applied/ignored per MODE and encoding: {log}; places that disagree with "
                       f"'ignored iff the type's output-denormal bit or IEEE is set': {wrong}"}
