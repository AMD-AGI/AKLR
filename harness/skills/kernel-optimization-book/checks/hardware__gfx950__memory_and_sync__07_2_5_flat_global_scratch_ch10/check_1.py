"""memory_and_sync.md §2.5 FLAT, GLOBAL, SCRATCH (ch10), line 135 (unmarked, no evidence):
    | To LDS | "cannot return data directly to LDS" | GLOBAL_LOAD_LDS_* | SCRATCH_LOAD_LDS_* |
and the list on §3 it points to: GLOBAL_LOAD_LDS_{UBYTE,SBYTE,USHORT,SSHORT,DWORD,DWORDX3,DWORDX4},
SCRATCH_LOAD_LDS_{UBYTE,SBYTE,USHORT,SSHORT,DWORD}, FLAT none.

Not a timing statement. Two tests on this stack:
  1. the gfx950 assembler (llvm-mc) accepts each GLOBAL/SCRATCH LDS form and rejects every FLAT one (and
     the FLAT-segment encoding of the LDS opcodes does not decode);
  2. on the GPU, one wave runs global_load_lds_dword, global_load_lds_dwordx4 and scratch_load_lds_dword with
     M0 = LDS base and the LDS is read back: lane i's element must be at M0 + i*size (mismatch count 0).
"""
import os, re, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "hardware__gfx950__memory_and_sync__07_2_5_flat_global_scratch_ch10",
        "page": "hardware/gfx950/memory_and_sync.md", "statements": [135]}
HERE = Path(__file__).resolve().parent
LLVM = "/opt/rocm/llvm/bin"

ASM = {  # instruction -> what the page says (True: exists on gfx950)
    "global_load_lds_ubyte v[0:1], off": True, "global_load_lds_sbyte v[0:1], off": True,
    "global_load_lds_ushort v[0:1], off": True, "global_load_lds_sshort v[0:1], off": True,
    "global_load_lds_dword v[0:1], off": True, "global_load_lds_dwordx3 v[0:1], off": True,
    "global_load_lds_dwordx4 v[0:1], off": True, "global_load_lds_dword v0, s[0:1]": True,
    "scratch_load_lds_ubyte v0, off": True, "scratch_load_lds_sbyte v0, off": True,
    "scratch_load_lds_ushort v0, off": True, "scratch_load_lds_sshort v0, off": True,
    "scratch_load_lds_dword v0, off": True, "scratch_load_lds_dword off, s0": True,
    "scratch_load_lds_dwordx3 v0, off": False, "scratch_load_lds_dwordx4 v0, off": False,
    "flat_load_lds_dword v[0:1]": False, "flat_load_lds_dwordx4 v[0:1]": False,
    "flat_load_lds_ubyte v[0:1]": False, "flat_load_dword v1, v[0:1] lds": False,
}
# global_load_lds_dword / _dwordx4 encodings with the segment field set to FLAT (0) instead of GLOBAL (2)
FLAT_SEG = {"global_load_lds_dword with SEG=FLAT": "0x00,0x00,0xa8,0xdc,0x00,0x00,0x7f,0x00",
            "global_load_lds_dwordx4 with SEG=FLAT": "0x00,0x00,0xf4,0xdd,0x00,0x00,0x7f,0x00"}


def assembles(text):
    out = subprocess.run([f"{LLVM}/llvm-mc", "-arch=amdgcn", "-mcpu=gfx950", "-show-encoding"], input=text,
                         capture_output=True, text=True)
    return "encoding:" in out.stdout and "error" not in out.stderr


def decodes(raw):
    out = subprocess.run([f"{LLVM}/llvm-mc", "-arch=amdgcn", "-mcpu=gfx950", "-disassemble"], input=raw,
                         capture_output=True, text=True)
    return "invalid instruction encoding" not in out.stderr


def run():
    points = []
    wrong = []
    for ins, page in ASM.items():
        ok = assembles(ins)
        if ok != page:
            wrong.append(ins)
        points.append(kb.value({"op": "isa", "test": "llvm-mc gfx950 accepts", "instruction": ins,
                                "page_says": int(page)}, [float(ok)], what="assembles (1 yes, 0 no)",
                               unit="bool", line=135, original=True))
    for name, raw in FLAT_SEG.items():
        ok = decodes(raw)
        if ok:
            wrong.append(name)
        points.append(kb.value({"op": "isa", "test": "llvm-mc gfx950 decodes", "instruction": name,
                                "page_says": 0}, [float(ok)], what="decodes (1 yes, 0 no)", unit="bool",
                               line=135, original=True))
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "lds_probe"
        subprocess.run(["hipcc", "--offload-arch=gfx950", "-O2", "-w", str(HERE / "lds_probe.hip"), "-o", str(exe)],
                       check=True, capture_output=True)
        text = ""
        with kb.card():
            for _ in range(3):  # three launches in this process
                text += subprocess.run([str(exe)], capture_output=True, text=True, timeout=60).stdout
    counts = {}
    for name, bad in re.findall(r"(\S+) mismatches (\d+) of", text):
        counts.setdefault(name, []).append(float(bad))
    for name in ("global_load_lds_dword", "global_load_lds_dwordx4", "scratch_load_lds_dword"):
        got = counts.get(name, [-1.0])
        if any(c != 0 for c in got):
            wrong.append(name + " on GPU")
        points.append(kb.value({"op": "isa", "test": "gfx950 GPU writes LDS", "instruction": name, "lanes": 64},
                               got, what="LDS words differing from source (0 = data landed at M0 + lane*size)",
                               unit="count", line=135, original=True))
    finding = ("all GLOBAL_LOAD_LDS_* and SCRATCH_LOAD_LDS_{UBYTE..DWORD} forms assemble for gfx950, SCRATCH x3/x4 "
               "and every FLAT LDS form are rejected, the FLAT-segment encodings do not decode, and on the GPU "
               "global_load_lds_dword/_dwordx4 and scratch_load_lds_dword put exact data in LDS"
               if not wrong else f"disagreements with the page: {wrong}")
    return {"points": points, "finding": finding}
