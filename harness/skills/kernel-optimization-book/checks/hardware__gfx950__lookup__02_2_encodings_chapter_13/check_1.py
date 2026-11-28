"""hardware/gfx950/lookup.md, section "2. Encodings (chapter 13)", line 106 (unmarked, no evidence ids):
the table "| Format | ENCODING ("Must be") | OP | § | Instructions |" (lines 106-121) and the decoding rule under it
(match ENCODING longest value first, extract OP, look it up in the §12 file; worked examples 0xD1010000 -> V_ADD_F32,
0xD3B24000 -> V_PK_ADD_F32; FLAT SEG [15:14] = 0, 2, 1 for FLAT, GLOBAL, SCRATCH).

The table is read from the ISA manual, so no timing decides it. What decides it is the gfx950 decoder of the stack
(LLVM's AMDGPU disassembler, /opt/rocm/llvm/bin/llvm-mc -mcpu=gfx950): for every "Opcode: N" heading of each §12
file the check builds an instruction word with the table's ENCODING value at the table's bits and N at the table's
OP bits (every other field 0, extra dwords 0), disassembles it and compares the mnemonic with the §12 heading.
A second part runs raw words on the GPU: a VOP1 instruction (V_MOV_B32, V_CVT_F32_I32) promoted to VOP3A with
OP = VOP1 opcode + 320 (what LLVM emits) and with OP = the number ch12_11 / the §13 VOP3 Opcodes table print
(VOP1 opcode + 384), and checks which one computes the instruction.
Control: the same with the OP field shifted up by one bit (a wrong OP position) must collapse the match rate.
No GPU is used.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb
import re, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

META = {"order": "hardware__gfx950__lookup__02_2_encodings_chapter_13", "page": "hardware/gfx950/lookup.md",
        "statements": [106]}

BOOK = Path("/exp/aklr/harness/skills/kernel-optimization-book/hardware/gfx950/cdna4")
MC = "/opt/rocm/llvm/bin/llvm-mc"

# format: (§12 file, encoding (hi, lo, value-bits), OP (hi, lo), dwords) -- as on the page, lines 108-121
TABLE = {
    "SOP2": ("ch12_01_sop2_instructions.md", (31, 30, "10"), (29, 23), 1),
    "SOPK": ("ch12_02_sopk_instructions.md", (31, 28, "1011"), (27, 23), 1),
    "SOP1": ("ch12_03_sop1_instructions.md", (31, 23, "101111101"), (15, 8), 1),
    "SOPC": ("ch12_04_sopc_instructions.md", (31, 23, "101111110"), (22, 16), 1),
    "SOPP": ("ch12_05_sopp_instructions.md", (31, 23, "101111111"), (22, 16), 1),
    "SMEM": ("ch12_06_smem_instructions.md", (31, 26, "110000"), (25, 18), 2),
    "VOP2": ("ch12_07_vop2_instructions.md", (31, 31, "0"), (30, 25), 1),
    "VOP1": ("ch12_08_vop1_instructions.md", (31, 25, "0111111"), (16, 9), 1),
    "VOPC": ("ch12_09_vopc_instructions.md", (31, 25, "0111110"), (24, 17), 1),
    "VOP3A/B": ("ch12_11_vop3a_vop3b_instructions.md", (31, 26, "110100"), (25, 16), 2),
    "VOP3P": ("ch12_10_vop3p_instructions.md", (31, 23, "110100111"), (22, 16), 2),
    "DS": ("ch12_12_lds_instructions.md", (31, 26, "110110"), (24, 17), 2),
    "MTBUF": ("ch12_14_mtbuf_instructions.md", (31, 26, "111010"), (18, 15), 2),
    "MUBUF": ("ch12_13_mubuf_instructions.md", (31, 26, "111000"), (24, 18), 2),
    "FLAT/GLOBAL/SCRATCH": ("ch12_15_flat_scratch_and_global_instructions.md", (31, 26, "110111"), (24, 18), 2),
}
SEG = {"FLAT": 0, "GLOBAL": 2, "SCRATCH": 1}


def opcodes(name):
    text = (BOOK / name).read_text()
    return [(h, int(n)) for h, n in re.findall(r"^#+\s+(\S+)\s*\n+\s*Opcode:\s*(\d+)", text, re.M)]


def disasm(words):
    data = ",".join(f"0x{b:02x}" for w in words for b in w.to_bytes(4, "little"))
    out = subprocess.run([MC, "-triple=amdgcn", "-mcpu=gfx950", "--disassemble"], input=data,
                         capture_output=True, text=True).stdout
    lines = [l.strip() for l in out.splitlines() if l.strip() and not l.strip().startswith(".")]
    return lines[0].split()[0] if lines else None


def norm(mnemonic):
    return re.sub(r"_(e32|e64|sdwa|dpp)$", "", mnemonic.lower()) if mnemonic else None


def word(enc, op, n, extra=0, seg=None):
    hi, lo, bits = enc
    w = int(bits, 2) << lo
    ohi, olo = op
    w |= (n & ((1 << (ohi - olo + 1)) - 1)) << (olo + extra)
    if seg is not None:
        w |= seg << 14
    return w & 0xFFFFFFFF


def rate(fmt, shift):
    name, enc, op, dwords = TABLE[fmt]
    rows = opcodes(name)
    jobs = []
    for heading, n in rows:
        seg = SEG.get(heading.split("_")[0]) if fmt.startswith("FLAT") else None
        jobs.append([word(enc, op, n, shift, seg)] + [0] * (dwords - 1 + 2))  # trailing zeros: room for a literal
    with ThreadPoolExecutor(32) as pool:
        got = list(pool.map(disasm, jobs))
    hits = [norm(g) == h.lower() for (h, _), g in zip(rows, got)]
    misses = [(h, n, g) for (h, n), g, ok in zip(rows, got, hits) if not ok]
    return sum(hits) / max(1, len(rows)), len(rows), misses


PROBE_HEAD = """.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
.text
.globl probe
.p2align 8
.type probe,@function
probe:
  s_load_dwordx2 s[2:3], s[0:1], 0
  v_lshlrev_b32 v2, 2, v0
  v_add_u32 v3, 3, v0
  s_waitcnt lgkmcnt(0)
"""
PROBE_TAIL = """  s_endpgm
.rodata
.p2align 6
.amdhsa_kernel probe
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_next_free_vgpr 8
  .amdhsa_next_free_sgpr 8
  .amdhsa_accum_offset 8
.end_amdhsa_kernel
.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.kernels:
  - .name: probe
    .symbol: probe.kd
    .kernarg_segment_size: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .wavefront_size: 64
    .sgpr_count: 8
    .vgpr_count: 8
    .max_flat_workgroup_size: 64
    .args:
      - {.size: 8, .offset: 0, .value_kind: global_buffer, .address_space: global}
...
.end_amdgpu_metadata
"""
# (name, VOP1 opcode, expected int32 result of lane t from input t+3)
PROBES = [("V_MOV_B32", 1, lambda t: t + 3),
          ("V_CVT_F32_I32", 5, lambda t: __import__("struct").unpack("<i", __import__("struct").pack("<f", float(t + 3)))[0])]


def gpu_probe():
    """Each probe instruction as a raw VOP3A word at OP = op + 320 and at op + 384; lanes that compute it right."""
    import ctypes, tempfile, torch
    body, slots = [], []
    for name, op, _ in PROBES:
        for base in (320, 384):
            word0 = (0b110100 << 26) | ((op + base) << 16) | 1          # VDST = v1
            body += [f"  .long 0x{word0:08X}, 0x00000103", f"  global_store_dword v2, v1, s[2:3] offset:{256 * len(slots)}"]
            slots.append((name, op, base))
    with tempfile.TemporaryDirectory() as tmp:
        src, obj, co = (Path(tmp) / n for n in ("k.s", "k.o", "k.co"))
        src.write_text(PROBE_HEAD + "\n".join(body) + "\n" + PROBE_TAIL)
        subprocess.run(["/opt/rocm/llvm/bin/clang", "-x", "assembler", "-target", "amdgcn-amd-amdhsa",
                        "-mcpu=gfx950", "-c", str(src), "-o", str(obj)], check=True)
        subprocess.run(["/opt/rocm/llvm/bin/ld.lld", "-shared", str(obj), "-o", str(co)], check=True)
        data = co.read_bytes()
    hip = ctypes.CDLL("libamdhip64.so")
    out = torch.zeros(64 * len(slots), dtype=torch.int32, device="cuda")
    mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
    assert hip.hipModuleLoadData(ctypes.byref(mod), data) == 0
    assert hip.hipModuleGetFunction(ctypes.byref(fn), mod, b"probe") == 0
    arg = ctypes.c_void_p(out.data_ptr())
    args = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.pointer(arg), ctypes.c_void_p))
    with kb.card():
        assert hip.hipModuleLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, None, args, None) == 0
        torch.cuda.synchronize()
    got = out.cpu().tolist()
    result = []
    for i, (name, op, base) in enumerate(slots):
        want = {n: f for n, _, f in PROBES}[name]
        ok = sum(got[64 * i + t] == want(t) for t in range(64)) / 64
        result.append((name, op, base, ok, got[64 * i]))
    return result


def run():
    points, notes = [], []
    for fmt in TABLE:
        frac, count, misses = rate(fmt, 0)
        place = {"op": "isa_encoding", "arch": "gfx950", "format": fmt, "opcodes": count}
        points.append(kb.value(place, [frac], what="fraction of §12 opcodes the decoder names as §12 does",
                               claimed=1.0, unit="fraction", tolerance_pct=5.0, original=True, line=106,
                               misses=[list(m) for m in misses][:40]))
        notes.append(f"{fmt}: {frac:.3f} of {count}")
        cfrac, _, _ = rate(fmt, 1)
        points.append(kb.value({**place, "op_field": "shifted up 1 bit"}, [cfrac],
                               what="same, OP placed one bit too high (control)", unit="fraction",
                               control=True, line=106))
    examples = {}
    for w, want in ((0xD1010000, "v_add_f32"), (0xD3B24000, "v_pk_add_f32")):
        got = norm(disasm([w, 0, 0]))
        examples[hex(w)] = got
        points.append(kb.value({"op": "isa_encoding", "arch": "gfx950", "word": hex(w)}, [1.0 if got == want else 0.0],
                               what=f"page's worked example decodes to {want}", claimed=1.0, unit="fraction",
                               tolerance_pct=0.0, original=True, line=106, decoded=got))
    for name, op, base, ok, lane0 in gpu_probe():
        points.append(kb.value({"op": "isa_encoding", "arch": "gfx950", "format": "VOP3A (promoted VOP1)",
                                "instruction": name, "op_field": op + base, "rule": f"VOP1 opcode + {base}"}, [ok],
                               what="fraction of lanes on the GPU computing the instruction", unit="fraction",
                               claimed=1.0, tolerance_pct=0.0, original=(base == 384), line=106, lane0=lane0))
        notes.append(f"GPU {name} at OP={op + base}: {ok:.2f} of lanes right (lane0 word 0x{lane0 & 0xFFFFFFFF:08x})")
    return {"points": points, "finding": "; ".join(notes) + f"; examples {examples}"}
