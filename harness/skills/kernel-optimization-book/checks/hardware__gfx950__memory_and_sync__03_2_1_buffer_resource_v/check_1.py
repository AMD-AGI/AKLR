"""hardware/gfx950/memory_and_sync.md, section 2.1 "Buffer resource (V#)", line 72 (no evidence id, unmarked):

  "A resource set to all zeros acts as an unbound texture or buffer (return 0,0,0,0)." And "The resource's data
  format must not be INVALID; that format has specific meaning (unbound resource)" -- for that case the opcode's
  implied format does not replace it (9.1.4), so check Data format on a hand-built descriptor.

This is a functional statement, not a timing: the check builds vsharp.hip (beside this file) with hipcc for gfx950
and launches one wave of 64 lanes per case, each lane doing buffer_load_dword / buffer_store_dword (non-FORMAT,
raw, offen, voffset = 4*lane) through a V# whose four words are kernel arguments (so they sit in SGPRs; the
compiled code is checked to contain buffer_load_dword and buffer_store_dword). The source holds 1000+lane, the
output a sentinel -7. A value point counts the lanes of 64 that read the stored data / read 0 / whose store landed,
over 3 launches. Data format (DFMT) is V# bits 114:111 = word3 bits 18:15; num format bits 110:108 = word3 14:12.

FORMAT loads (buffer_load_format_x) are left out on purpose: with DFMT=15, NFMT=7 one hung the GPU (HW exception,
GPU Hang) on 2026-11-27; this check must not risk that on another card.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "hardware__gfx950__memory_and_sync__03_2_1_buffer_resource_v",
        "page": "hardware/gfx950/memory_and_sync.md", "statements": [72]}
HERE = Path(__file__).resolve().parent
LAUNCHES = 3


def _build(folder: Path) -> Path:
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    exe = folder / "vsharp"
    subprocess.run([hipcc, "--offload-arch=gfx950", "-O2", "-o", str(exe), str(HERE / "vsharp.hip")],
                   check=True, capture_output=True, timeout=300)
    asm = folder / "vsharp.s"
    subprocess.run([hipcc, "--offload-arch=gfx950", "-O2", "--cuda-device-only", "-S", "-o", str(asm),
                    str(HERE / "vsharp.hip")], check=True, capture_output=True, timeout=300)
    text = asm.read_text()
    assert "buffer_load_dword " in text and "buffer_store_dword " in text, "compiler did not emit buffer ops"
    return exe


def _launch(exe: Path, op: str, words, mode: str) -> dict:
    out = subprocess.run([str(exe), op, *[hex(w) for w in words], mode], capture_output=True, text=True,
                         timeout=60).stdout
    line = [l for l in out.splitlines() if l.startswith("RESULT")][0]
    return {k: (int(v, 0) if v.startswith("0x") else int(v)) for k, v in (p.split("=") for p in line.split()[1:])}


def run():
    kb.take_gpu()  # nothing else on the card while we launch
    points, rows = [], []
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(Path(tmp))
        dfmt4 = 4 << 15            # DFMT=4 (32), NFMT=0: CK's gfx9 word3 0x00020000
        flydsl = (7 << 12) | (4 << 15)  # FlyDSL's make_buffer_ptr word3 on gfx950: 0x00027000
        cases = [
            # name, op, words (w0,w1 filled with the source address when mode=src), mode, what is counted, claimed
            ("all-zero V#", "load", (0, 0, 0, 0), "zero", "zero", 64, True),
            ("all-zero V#", "store", (0, 0, 0, 0), "zero", "intact", 64, True),
            ("valid base, num_records=256, DFMT=0 (INVALID), NFMT=0", "load", (0, 0, 256, 0), "src", "zero", 64, True),
            ("valid base, num_records=256, DFMT=0 (INVALID), NFMT=0", "store", (0, 0, 256, 0), "src", "intact", 64, True),
            ("valid base, num_records=256, DFMT=0 (INVALID), NFMT=7", "load", (0, 0, 256, 7 << 12), "src", "zero", 64, True),
            ("valid base, num_records=256, DFMT=4, NFMT=0", "load", (0, 0, 256, dfmt4), "src", "data", 64, False),
            ("valid base, num_records=256, DFMT=4, NFMT=0", "store", (0, 0, 256, dfmt4), "src", "landed", 64, False),
            ("valid base, num_records=256, DFMT=4, NFMT=7 (FlyDSL)", "load", (0, 0, 256, flydsl), "src", "data", 64, False),
            ("valid base, num_records=256, DFMT=1", "load", (0, 0, 256, 1 << 15), "src", "data", 64, False),
            ("valid base, num_records=256, DFMT=14", "load", (0, 0, 256, 14 << 15), "src", "data", 64, False),
            ("valid base, num_records=256, DFMT=15", "load", (0, 0, 256, 15 << 15), "src", "zero", None, False),
            ("valid base, num_records=256, DFMT=15", "store", (0, 0, 256, 15 << 15), "src", "intact", None, False),
            ("valid base, num_records=0, DFMT=4", "load", (0, 0, 0, dfmt4), "src", "zero", 64, False),
        ]
        for name, op, words, mode, count, claimed, original in cases:
            got = [_launch(exe, op, words, mode) for _ in range(LAUNCHES)]
            readings = [float(g[count]) for g in got]
            rows.append(f"{op:5s} {name}: {got[0]}")
            what = {"zero": "lanes of 64 that read 0", "data": "lanes of 64 that read the stored data",
                    "intact": "lanes of 64 whose store was dropped", "landed": "lanes of 64 whose store landed"}[count]
            place = {"op": f"buffer_{op}_dword", "vsharp": name, "word3": hex(words[3]),
                     "num_records": words[2]}
            points.append(kb.value(place, readings, what=what, claimed=claimed, unit="lanes", tolerance_pct=0.0,
                                   original=original, line=72))
    print("\n".join(rows))
    return {"points": points, "rows": rows,
            "finding": "On gfx950 an all-zero V# returns 0 and drops stores; a V# with valid base and num_records "
                       "but DFMT=0 (or DFMT=15) also returns 0 and drops stores for non-FORMAT buffer_load/"
                       "store_dword; DFMT 1-14 all read and write normally, so only DFMT in {0,15} must be avoided."}
