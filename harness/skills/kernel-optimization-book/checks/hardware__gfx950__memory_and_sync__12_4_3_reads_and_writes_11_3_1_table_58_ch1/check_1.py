"""memory_and_sync.md §4.3 Reads and writes, line 214 (unmarked, no evidence):
    "Any DS op reading or writing 64-bit or larger data must use an even-aligned VGPR" (§11.4). The DS ACC bit
    is described only as "VDST is Accumulation VGPR" (ch13 Table 95); DATA0/DATA1 are not mentioned.

A quote of the ISA manual, not a timing statement. Two tests on this stack:
  1. the gfx950 assembler (llvm-mc): which DS forms with odd/even VGPR and AGPR tuples it accepts, and
     whether the ACC bit applies to the DATA operands of writes (mixed VGPR/AGPR data is refused);
  2. on the GPU (ds_align.hip), one wave runs DS reads and writes whose 64/128-bit tuple starts at an odd
     register, emitted as raw dwords because the assembler refuses them, and with the ACC bit on writes.
     Each probe reports the first register of the run that held the data (64 of 64 lanes agree, the rest of
     v40..v47 / the LDS around it untouched), against the register the instruction encodes.
"""
import re, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "hardware__gfx950__memory_and_sync__12_4_3_reads_and_writes_11_3_1_table_58_ch1",
        "page": "hardware/gfx950/memory_and_sync.md", "statements": [214]}
HERE = Path(__file__).resolve().parent
LLVM = "/opt/rocm/llvm/bin"

ASM = {  # instruction -> accepted if the even-alignment rule (and ACC covering DATA) is what the toolchain enforces
    "ds_read_b64 v[2:3], v0": True, "ds_read_b64 v[1:2], v0": False,
    "ds_read_b96 v[2:4], v0": True, "ds_read_b96 v[1:3], v0": False,
    "ds_read_b128 v[4:7], v0": True, "ds_read_b128 v[1:4], v0": False,
    "ds_write_b64 v0, v[2:3]": True, "ds_write_b64 v0, v[1:2]": False,
    "ds_write_b128 v0, v[4:7]": True, "ds_write_b128 v0, v[1:4]": False,
    "ds_write2_b64 v0, v[2:3], v[4:5]": True, "ds_write2_b64 v0, v[1:2], v[4:5]": False,
    "ds_read2_b32 v[2:3], v0": True, "ds_read2_b32 v[1:2], v0": False,   # 2 x 32-bit = 64 bits of VDST
    "ds_read2st64_b32 v[1:2], v0": False, "ds_read2_b64 v[1:4], v0": False,
    "ds_read_b64 a[2:3], v0": True, "ds_read_b64 a[1:2], v0": False,
    "ds_write_b64 v0, a[2:3]": True, "ds_write_b64 v0, a[1:2]": False,
    "ds_write_b32 v0, a1": True,              # ACC bit on a write: DATA0 is an AGPR
    "ds_write2_b32 v0, a1, a2": True, "ds_write2_b32 v0, v1, a2": False,   # one ACC bit for both DATA
    "ds_read_b96_tr_b6 v[1:3], v0": True,     # the §4.4 exception
    "ds_read_b64_tr_b8 v[1:2], v0": False,
}


def assembles(text):
    out = subprocess.run([f"{LLVM}/llvm-mc", "-arch=amdgcn", "-mcpu=gfx950", "-show-encoding"], input=text,
                         capture_output=True, text=True)
    return "encoding:" in out.stdout and "error" not in out.stderr


def run():
    points, wrong = [], []
    for ins, want in ASM.items():
        ok = assembles(ins)
        if ok != want:
            wrong.append(ins)
        points.append(kb.value({"op": "isa", "test": "llvm-mc gfx950 accepts", "instruction": ins,
                                "rule_predicts": int(want)}, [float(ok)], what="assembles (1 yes, 0 no)",
                               unit="bool", line=214, original=True))
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "ds_align"
        subprocess.run(["hipcc", "--offload-arch=gfx950", "-O2", "-w", str(HERE / "ds_align.hip"), "-o", str(exe)],
                       check=True, capture_output=True)
        text = ""
        with kb.card():
            for _ in range(3):  # three launches in this process
                text += subprocess.run([str(exe)], capture_output=True, text=True, timeout=60).stdout
    got = {}
    for name, lanes, start, clean in re.findall(r"(\S+) lanes (\d+) run_start (-?\d+) clean (\d+)", text):
        got.setdefault(name, []).append((int(lanes), int(start), int(clean)))
    gpu = {}
    for name in ("ds_read_b64_v40", "ds_read_b64_v41", "ds_read_b128_v40", "ds_read_b128_v41",
                 "ds_write_b64_v40", "ds_write_b64_v41", "ds_write_b128_v40", "ds_write_b128_v41", "ds_read2_b32_v40", "ds_read2_b32_v41", "ds_read_b96_v40", "ds_read_b96_v41",
                 "ds_write_b96_v40", "ds_write_b96_v41", "ds_read2_b64_v40", "ds_read2_b64_v41",
                 "ds_read_b64_a40", "ds_read_b64_a41", "ds_write_b64_acc_data_a40", "ds_write_b64_acc_data_a41",
                 "ds_write_b32_acc_data_a40"):
        runs = got.get(name, [])
        encoded = int(name[-2:])
        starts = [float(s) if lanes == 64 and clean == 64 else -1.0 for lanes, s, clean in runs] or [-1.0]
        gpu[name] = starts
        points.append(kb.value({"op": "isa", "test": "gfx950 GPU DS register tuple", "instruction": name,
                                "encoded_first_register": encoded,
                                "register_file": "agpr" if "_a4" in name else "vgpr"},
                               starts, what="first register of the run holding the data, all 64 lanes "
                               "(-1: lanes disagree or other registers/LDS touched)", claimed=float(encoded),
                               unit="register", tolerance_pct=0.1, line=214, original=True))
    snapped = [n for n, s in gpu.items() if s and s[0] != int(n[-2:])]
    finding = ("llvm-mc refuses every odd 64-bit-or-wider DS VGPR/AGPR tuple (incl. ds_read2_b32; b96_tr_b6 "
               "exempt) and mixed VGPR/AGPR DATA, i.e. the ACC bit covers DATA0/DATA1; on the GPU only the "
               "single-address reads ds_read_b64/b96/b128 (VGPR and AGPR) ignore the low bit of an odd VDST and "
               f"silently fill the even register below ({snapped}); ds_read2_b32/b64 and every write honour an "
               "odd tuple; with ACC set, write data is taken from AGPRs"
               + (f"; assembler disagreements: {wrong}" if wrong else ""))
    return {"points": points, "finding": finding}
