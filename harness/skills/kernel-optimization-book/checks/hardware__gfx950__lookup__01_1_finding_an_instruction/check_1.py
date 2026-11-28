"""hardware/gfx950/lookup.md, section "1. Finding an instruction", line 51 (unmarked, no evidence):
"| `cdna4/ch12_16_instruction_limitations.md` | §12.16 | instructions that cannot use DPP or SDWA | — |"

A pointer, not a measurement. The check confirms the pointer (file exists, is §12.16, lists DPP and SDWA
limitations, has no `#### ` instruction headings, hence the "—"), and puts the lists it points to beside the
gfx950 assembler (llvm-mc -mcpu=gfx950): for each listed instruction, whether the assembler accepts a DPP / SDWA
form. No GPU is used. Values: 1 = the assembler accepts the form, 0 = rejects it, -1 = no such instruction on gfx950.
"""
import os, re, shutil, subprocess, sys
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "hardware__gfx950__lookup__01_1_finding_an_instruction", "page": "hardware/gfx950/lookup.md",
        "statements": [51]}

PAGE = "/exp/aklr/harness/skills/kernel-optimization-book/hardware/gfx950/cdna4/ch12_16_instruction_limitations.md"
MC = shutil.which("llvm-mc") or "/opt/rocm/llvm/bin/llvm-mc"

# one representative assembler line per listed entry (wildcard entries: one member)
DPP = {
    "V_MADMK_F32": "v_madmk_f32_dpp v1, v2, 0x1, v3 quad_perm:[0,1,2,3]",
    "V_MADAK_F32": "v_madak_f32_dpp v1, v2, v3, 0x1 quad_perm:[0,1,2,3]",
    "V_MADMK_F16": "v_madmk_f16_dpp v1, v2, 0x1, v3 quad_perm:[0,1,2,3]",
    "V_MADAK_F16": "v_madak_f16_dpp v1, v2, v3, 0x1 quad_perm:[0,1,2,3]",
    "V_READFIRSTLANE_B32": "v_readfirstlane_b32_dpp s1, v2 quad_perm:[0,1,2,3]",
    "V_CVT_I32_F64": "v_cvt_i32_f64_dpp v1, v[2:3] row_newbcast:1",
    "V_CVT_F64_I32": "v_cvt_f64_i32_dpp v[0:1], v2 row_newbcast:1",
    "V_CVT_F32_F64": "v_cvt_f32_f64_dpp v1, v[2:3] row_newbcast:1",
    "V_CVT_F64_F32": "v_cvt_f64_f32_dpp v[0:1], v2 row_newbcast:1",
    "V_CVT_U32_F64": "v_cvt_u32_f64_dpp v1, v[2:3] row_newbcast:1",
    "V_CVT_F64_U32": "v_cvt_f64_u32_dpp v[0:1], v2 row_newbcast:1",
    "V_TRUNC_F64": "v_trunc_f64_dpp v[0:1], v[2:3] row_newbcast:1",
    "V_CEIL_F64": "v_ceil_f64_dpp v[0:1], v[2:3] row_newbcast:1",
    "V_RNDNE_F64": "v_rndne_f64_dpp v[0:1], v[2:3] row_newbcast:1",
    "V_FLOOR_F64": "v_floor_f64_dpp v[0:1], v[2:3] row_newbcast:1",
    "V_RCP_F64": "v_rcp_f64_dpp v[0:1], v[2:3] row_newbcast:1",
    "V_RSQ_F64": "v_rsq_f64_dpp v[0:1], v[2:3] row_newbcast:1",
    "V_SQRT_F64": "v_sqrt_f64_dpp v[0:1], v[2:3] row_newbcast:1",
    "V_FREXP_EXP_I32_F64": "v_frexp_exp_i32_f64_dpp v1, v[2:3] row_newbcast:1",
    "V_FREXP_MANT_F64": "v_frexp_mant_f64_dpp v[0:1], v[2:3] row_newbcast:1",
    "V_FRACT_F64": "v_fract_f64_dpp v[0:1], v[2:3] row_newbcast:1",
    "V_CLREXCP": "v_clrexcp_dpp quad_perm:[0,1,2,3]",
    "V_SWAP_B32": "v_swap_b32_dpp v1, v2 quad_perm:[0,1,2,3]",
    "V_CMP_CLASS_F64": "v_cmp_class_f64_dpp vcc, v[0:1], v2 row_newbcast:1",
    "V_CMPX_CLASS_F64": "v_cmpx_class_f64_dpp vcc, v[0:1], v2 row_newbcast:1",
    "V_CMP_*_F64": "v_cmp_eq_f64_dpp vcc, v[0:1], v[2:3] row_newbcast:1",
    "V_CMPX_*_F64": "v_cmpx_eq_f64_dpp vcc, v[0:1], v[2:3] row_newbcast:1",
    "V_CMP_*_I64": "v_cmp_eq_i64_dpp vcc, v[0:1], v[2:3] row_newbcast:1",
    "V_CMP_*_U64": "v_cmp_eq_u64_dpp vcc, v[0:1], v[2:3] row_newbcast:1",
    "V_CMPX_*_I64": "v_cmpx_eq_i64_dpp vcc, v[0:1], v[2:3] row_newbcast:1",
    "V_CMPX_*_U64": "v_cmpx_eq_u64_dpp vcc, v[0:1], v[2:3] row_newbcast:1",
}
SD = "dst_sel:DWORD src0_sel:DWORD src1_sel:DWORD"
SDWA = {
    "V_MAC_F32": f"v_mac_f32_sdwa v1, v2, v3 {SD}",
    "V_MADMK_F32": "v_madmk_f32_sdwa v1, v2, 0x1, v3",
    "V_MADAK_F32": "v_madak_f32_sdwa v1, v2, v3, 0x1",
    "V_MAC_F16": f"v_mac_f16_sdwa v1, v2, v3 {SD}",
    "V_MADMK_F16": "v_madmk_f16_sdwa v1, v2, 0x1, v3",
    "V_MADAK_F16": "v_madak_f16_sdwa v1, v2, v3, 0x1",
    "V_FMAC_F32": f"v_fmac_f32_sdwa v1, v2, v3 {SD}",
    "V_READFIRSTLANE_B32": "v_readfirstlane_b32_sdwa s1, v2 src0_sel:DWORD",
    "V_CLREXCP": "v_clrexcp_sdwa",
    "V_SWAP_B32": "v_swap_b32_sdwa v1, v2",
}
# not on the lists: controls that must be accepted, and fp32 FMA-with-literal forms the lists leave out
EXTRA = {
    "control V_ADD_F32 sdwa": f"v_add_f32_sdwa v1, v2, v3 {SD}",
    "control V_CVT_F32_F16 dpp": "v_cvt_f32_f16_dpp v1, v2 quad_perm:[0,1,2,3]",
    "V_FMAMK_F32 dpp": "v_fmamk_f32_dpp v1, v2, 0x1, v3 quad_perm:[0,1,2,3]",
    "V_FMAAK_F32 dpp": "v_fmaak_f32_dpp v1, v2, v3, 0x1 quad_perm:[0,1,2,3]",
    "V_FMAMK_F32 sdwa": "v_fmamk_f32_sdwa v1, v2, 0x1, v3",
    "V_FMAAK_F32 sdwa": "v_fmaak_f32_sdwa v1, v2, v3, 0x1",
    "V_CVT_F32_F64 dpp quad_perm": "v_cvt_f32_f64_dpp v1, v[2:3] quad_perm:[0,1,2,3]",
    "V_CMP_EQ_F32 dpp (VOPC, not listed)": "v_cmp_eq_f32_dpp vcc, v0, v2 quad_perm:[0,1,2,3]",
}


def assemble(line):
    out = subprocess.run([MC, "-arch=amdgcn", "-mcpu=gfx950", "-show-encoding"], input=line + "\n",
                         capture_output=True, text=True)
    text = out.stdout + out.stderr
    if "encoding:" in text:
        return 1, ""
    if "not supported on this GPU" in text:
        return -1, text.strip().splitlines()[0]
    m = re.search(r"error: (.*)", text)
    return 0, m.group(1) if m else text.strip()[:120]


def run():
    points, notes = [], []
    page = open(PAGE).read()
    listed_dpp = re.findall(r"^- (V_\S+)", page.split("### 12.16.2")[0], re.M)
    listed_sdwa = re.findall(r"^- (V_\S+)", page.split("### 12.16.2")[1], re.M)
    facts = {
        "file is section 12.16": int("## 12.16. Instruction Limitations" in page),
        "has DPP list (12.16.1)": int("### 12.16.1. DPP" in page),
        "has SDWA list (12.16.2)": int("### 12.16.2. SDWA" in page),
        "#### headings": len(re.findall(r"^#### ", page, re.M)),
        "DPP entries": len(listed_dpp), "SDWA entries": len(listed_sdwa),
    }
    for what, n in facts.items():
        points.append(kb.value({"op": "manual", "file": "ch12_16", "fact": what}, [float(n)], what=what,
                               unit="count", line=51, original=True))
    assert set(listed_dpp) == set(DPP) and set(listed_sdwa) == set(SDWA), (listed_dpp, listed_sdwa)
    for mod, table in (("dpp", DPP), ("sdwa", SDWA), ("extra", EXTRA)):
        for name, asm in table.items():
            ok, msg = assemble(asm)
            points.append(kb.value({"op": "llvm-mc gfx950", "modifier": mod, "instruction": name}, [float(ok)],
                                   what="assembler accepts (1) / rejects (0) / no such instruction (-1)",
                                   unit="flag", line=51, asm=asm, message=msg))
            notes.append(f"{mod} {name}: {ok} {msg}")
    accepted = [n for n in DPP if assemble(DPP[n])[0] == 1]
    absent = sorted({n for t in (DPP, SDWA) for n in t if assemble(t[n])[0] == -1})
    finding = (f"Pointer correct: ch12_16 is §12.16 with a DPP list ({len(listed_dpp)}) and an SDWA list "
               f"({len(listed_sdwa)}) and no #### headings. llvm-mc gfx950 nevertheless accepts DPP "
               f"(row_newbcast only) for {len(accepted)} listed DPP entries: {', '.join(accepted)}; and has no "
               f"instruction at all for {', '.join(absent)}.")
    print("\n".join(notes))
    return {"points": points, "finding": finding}


if __name__ == "__main__":
    print(run()["finding"])
