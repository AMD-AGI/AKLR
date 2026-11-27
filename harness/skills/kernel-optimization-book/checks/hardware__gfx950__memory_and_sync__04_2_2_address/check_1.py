"""hardware/gfx950/memory_and_sync.md, §2.2 Address, line 81 (no evidence cited; read from the CDNA4 ISA manual):

  "Address VGPRs (Table 42): `offen` only -> offset in VADDR; `idxen` only -> index; both -> index in VADDR,
  offset in VADDR+1. `inst_offset` is a 12-bit "Unsigned byte offset" (Table 41) and "is present, regardless of"
  OFFEN (Table 44). SOFFSET "Must be an SGPR, M0, or inline constant" (Table 41). SGPR and VGPR offsets are
  unsigned 32-bit (Table 46)."

The statement is a reading of the manual, not a performance relation. This check makes each clause a functional
probe on the card (buf_addr.hip: one hand-written buffer_load_dword per clause, data[i] = 1000 + i, so the dword
read back names the byte address the hardware composed and 0 means out of range) and an assembler probe
(llvm-mc -mcpu=gfx950: which SOFFSET operands and inst_offset values are accepted, and what is encoded).
Each point is a kb.value with unit "dword" (the index read, -1000 for a 0 return) or "bits"/"accepted".
"""
import ctypes
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "hardware__gfx950__memory_and_sync__04_2_2_address", "page": "hardware/gfx950/memory_and_sync.md",
        "statements": [81]}
HERE = Path(__file__).resolve().parent
LLVM_MC = "/opt/rocm/llvm/bin/llvm-mc"

# (test slot in buf_addr.hip, what, the dword index the statement implies, place extras)
PROBES = [
    (0, "idxen+offen: index in VADDR, offset in VADDR+1 (stride 16, idx 3, off 8, inst 4)", 15, {"mode": "idxen+offen"}),
    (1, "idxen+offen, values swapped (idx 8, off 4, inst 4)", 34, {"mode": "idxen+offen swapped"}),
    (2, "idxen only: VADDR is the index (stride 16, idx 5, inst 4)", 21, {"mode": "idxen"}),
    (3, "offen only: VADDR is the byte offset (off 40, inst 8)", 12, {"mode": "offen"}),
    (4, "OFFEN=0: inst_offset 8 still added", 2, {"mode": "no vaddr, inst_offset"}),
    (5, "inst_offset 4092 (12-bit field max region)", 1023, {"mode": "inst_offset 4092"}),
    (6, "SOFFSET as inline constant 64", 16, {"mode": "soffset inline 64"}),
    (7, "SOFFSET in M0 = 128", 32, {"mode": "soffset m0"}),
    (8, "VGPR offset 0xfffffffc is unsigned: out of range (num_records 256) -> 0, not data[-1]", -1000,
     {"mode": "voffset 0xfffffffc"}),
    (9, "SGPR offset 0xfffffffc is unsigned: out of range -> 0, not data[-1]", -1000, {"mode": "soffset 0xfffffffc"}),
    (10, "control: same descriptor, voffset 4 + soffset 8 in range", 67, {"mode": "control in range"}),
    (11, "hand-written offset:4100 is encoded as 4100 & 0xfff = 4 by the assembler, no error", 1,
     {"mode": "inst_offset 4100 in asm"}),
    (12, "beside the statement (line 84): offen voffset 6 reads bytes 6..9 unaligned (0x03EA0000 - 1000), "
         "not data[1] with the 2 LSBs dropped (1)", 0x03EA0000 - 1000, {"mode": "unaligned voffset 6"}),
]


def _gpu_probe():
    hsaco = Path(tempfile.mkdtemp()) / "buf_addr.hsaco"
    subprocess.run(["hipcc", "--genco", "--offload-arch=gfx950", "-O2", str(HERE / "buf_addr.hip"), "-o", str(hsaco)],
                   check=True, capture_output=True)
    import torch
    hip = ctypes.CDLL("/opt/rocm/lib/libamdhip64.so")
    data = (torch.arange(4096, dtype=torch.int32, device="cuda") + 1000)
    out = torch.full((16,), -7, dtype=torch.int32, device="cuda")
    module, func = ctypes.c_void_p(), ctypes.c_void_p()
    assert hip.hipModuleLoad(ctypes.byref(module), str(hsaco).encode()) == 0
    assert hip.hipModuleGetFunction(ctypes.byref(func), module, b"probe") == 0
    a0, a1, a2 = ctypes.c_void_p(data.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_uint32(0xFFFFFFFC)
    args = (ctypes.c_void_p * 3)(*[ctypes.cast(ctypes.byref(x), ctypes.c_void_p) for x in (a0, a1, a2)])
    with kb.card():
        torch.cuda.synchronize()
        assert hip.hipModuleLaunchKernel(func, 1, 1, 1, 64, 1, 1, 0, None, args, None) == 0
        assert hip.hipDeviceSynchronize() == 0
    return [int(v) - 1000 for v in out.cpu().tolist()]


def _asm(line):
    """(accepted, encoded 12-bit offset field, soffset byte) of one MUBUF line under llvm-mc -mcpu=gfx950."""
    p = subprocess.run([LLVM_MC, "-arch=amdgcn", "-mcpu=gfx950", "-show-encoding"], input=line + "\n",
                       capture_output=True, text=True)
    if "encoding:" not in p.stdout:
        return False, None, None
    enc = [int(b, 16) for b in p.stdout.split("encoding: [")[1].split("]")[0].split(",")]
    return True, enc[0] | ((enc[1] & 0x0F) << 8), enc[7]


def run():
    points = []
    got = _gpu_probe()
    for slot, what, want, extra in PROBES:
        points.append(kb.value({"op": "mubuf_address", **extra}, [float(got[slot])], what=what, claimed=None,
                               unit="dword", line=81, expected=want, matches=got[slot] == want,
                               control=slot == 10))
    asm = {}
    for so in ["s5", "m0", "64", "-16", "0.5", "0x1000", "v2"]:
        ok, _, _ = _asm(f"buffer_load_dword v1, v0, s[0:3], {so} offen")
        asm[f"soffset {so}"] = ok
        points.append(kb.value({"op": "mubuf_asm", "operand": f"soffset {so}"}, [1.0 if ok else 0.0],
                               what=f"llvm-mc accepts SOFFSET={so}", unit="accepted", line=81))
    for off in [4092, 4095, 4096, 4100, 65535, 65536]:
        ok, field, _ = _asm(f"buffer_load_dword v1, off, s[0:3], 0 offset:{off}")
        asm[f"offset {off}"] = (ok, field)
        points.append(kb.value({"op": "mubuf_asm", "operand": f"offset {off}"}, [float(-1 if field is None else field)],
                               what=f"llvm-mc encoded offset field for offset:{off} (-1: rejected)", unit="bits",
                               line=81, accepted=ok))
    bad = [p["what"] for p in points if p["place"]["op"] == "mubuf_address" and not p["matches"]]
    finding = (f"GPU probes: {len(PROBES) - len(bad)}/{len(PROBES)} match the manual's composition "
               f"(mismatches: {bad}); assembler: {asm}")
    return {"points": points, "finding": finding, "gpu_dwords": got}
