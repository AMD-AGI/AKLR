"""flydsl/debug-flydsl-kernel.md, section "`buffer_load` offset units", line 371 (evidence E8):

  "Getting this wrong reads from a 4x-off address. Only offsets below a quarter of the buffer stay inside it;
  the rest run past its end, where a descriptor given `num_records_bytes` returns 0 and the default
  `max_size=True` reads whatever is mapped there or raises a GPU memory access fault (field, E8)."

E8: byte offsets passed to buffer_load(..., vec_width=4, dtype=T.i32) over FP8 buffers of 64 KiB-256 MiB: only the
first quarter of the threads read inside the buffer; max_size=True: fault at 64 and 256 MiB, garbage at 64 KiB and
4 MiB; num_records_bytes: reads past the end returned 0.

A functional check, no timing. probe.py (beside this file) launches one FlyDSL kernel in a process of its own (a
fault ends the process): thread t owns bytes [16t, 16t+16) of an FP8 buffer whose dword i holds i+1, and passes
either 16t (bytes, the mistake) or 16t//4 (dwords, right) to aiter's buffer_ops.buffer_load(..., vec_width=4,
dtype=T.i32). Descriptor: create_buffer_resource(src, max_size=True) or (..., num_records_bytes=size).
Placement "alone": the buffer is its own torch allocation; "neighbor": the first size bytes of one allocation whose
rest (3*size+16 bytes) holds 0x5A5A5A5A, so all a 4x-off load can reach is mapped and known. Each case: 2 launches.
Sizes cross the 1 GiB boundary where 4 x (byte offset) passes 2^32 and the 32-bit voffset wraps.
"""
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__debug-flydsl-kernel__23_buffer_load_offset_units",
        "page": "flydsl/debug-flydsl-kernel.md", "statements": [371]}
HERE = Path(__file__).resolve().parent
LAUNCHES = 2
KiB, MiB, GiB = 1 << 10, 1 << 20, 1 << 30


def _probe(size, desc, units, placement):
    p = subprocess.run([sys.executable, "-W", "ignore", str(HERE / "probe.py"), str(size), desc, units, placement],
                       capture_output=True, text=True, timeout=600, cwd="/tmp")
    text = p.stdout + p.stderr
    line = [l for l in text.splitlines() if l.startswith("RESULT")]
    fault = "Memory access fault" in text or "MEMORY_FAULT" in text
    if not line:
        assert fault, f"probe failed without a fault: {text[-2000:]}"
        return {"fault": 1}
    got = {k: int(v) for k, v in (kv.split("=") for kv in line[0].split()[1:])}
    got["fault"] = 0
    return got


def _name(size):
    return f"{size // GiB} GiB" if size >= GiB and size % GiB == 0 else (
        f"{size / GiB:.1f} GiB" if size >= GiB else f"{size // MiB} MiB" if size >= MiB else f"{size // KiB} KiB")


def run():
    kb.take_gpu()
    points, rows = [], []
    cases = []
    for size in (64 * KiB, 4 * MiB, 64 * MiB, 256 * MiB):
        cases += [(size, "nrec", "dwords", "alone"), (size, "nrec", "bytes", "alone"), (size, "max", "bytes", "alone")]
    for size in (64 * KiB, 64 * MiB):
        cases += [(size, "max", "bytes", "neighbor")]
    big = 3 * GiB // 2
    cases += [(big, "nrec", "dwords", "neighbor"), (big, "nrec", "bytes", "neighbor"), (big, "max", "bytes", "neighbor")]
    for size, desc, units, placement in cases:
        got = [_probe(size, desc, units, placement) for _ in range(LAUNCHES)]
        rows.append(f"{_name(size)} {desc} {units} {placement}: {got}")
        print(rows[-1], flush=True)
        place = {"op": "buffer_load vec4 i32 over fp8", "buffer": _name(size), "buffer_bytes": size,
                 "descriptor": "max_size=True" if desc == "max" else "num_records_bytes=size",
                 "offset": "byte offset (4x off)" if units == "bytes" else "byte offset // 4 (dword units)",
                 "placement": placement}
        original = size <= 256 * MiB and placement == "alone"
        faults = [float(g["fault"]) for g in got]
        if desc == "max" and placement == "alone":
            points.append(kb.value(place, faults, what="launches that raised a memory access fault (1 = fault)",
                                   unit="launches", tolerance_pct=0.0, original=original, line=371))
        if any(faults):
            continue
        n = [g["threads"] for g in got]
        if units == "dwords":
            points.append(kb.value(place, [g["match"] / t for g, t in zip(got, n)],
                                   what="fraction of threads that read their own 16 bytes", claimed=1.0,
                                   unit="fraction", tolerance_pct=0.0, original=False, control=True, line=371))
            continue
        # "only offsets below a quarter of the buffer stay inside it"
        inside = [g["match"] / t for g, t in zip(got, n)]
        points.append(kb.value(place, inside, what="fraction of threads whose load landed inside the buffer "
                               "(read the buffer's data at 4x their offset, mod 2^32)", claimed=0.25,
                               unit="fraction", tolerance_pct=0.0, original=original, line=371))
        if size > GiB:
            points.append(kb.value(place, [g["wrapped_inside"] / t for g, t in zip(got, n)],
                                   what="fraction of threads past the first quarter whose 4x offset wrapped at 2^32 "
                                   "back inside the buffer (the page implies 0)", unit="fraction", tolerance_pct=0.0,
                                   original=False, line=371))
        past = [t - g["inside"] for g, t in zip(got, n)]
        if desc == "nrec":
            points.append(kb.value(place, [g["past_end_zero"] / p for g, p in zip(got, past)],
                                   what="fraction of past-the-end threads that read 0", claimed=1.0,
                                   unit="fraction", tolerance_pct=0.0, original=original, line=371))
        elif placement == "neighbor":
            points.append(kb.value(place, [g["past_end_neighbor"] / p for g, p in zip(got, past)],
                                   what="fraction of past-the-end threads that read the neighbouring memory "
                                   "(0x5A5A5A5A)", claimed=1.0, unit="fraction", tolerance_pct=0.0,
                                   original=False, line=371))
        else:
            points.append(kb.value(place, [g["past_end_zero"] / p for g, p in zip(got, past)],
                                   what="fraction of past-the-end threads that read 0 (no fault; memory there "
                                   "was zero)", unit="fraction", tolerance_pct=0.0, original=original, line=371))
    return {"points": points, "rows": rows,
            "finding": "Byte offsets into buffer_load(vec4 i32) land 4x off: up to 1 GiB exactly 1/4 of threads read "
                       "inside, num_records_bytes returns 0 past the end, max_size=True reads the neighbouring "
                       "memory (zeros or another tensor's data) or faults (64/256 MiB alone); above 1 GiB the "
                       "32-bit voffset wraps and some past-the-quarter threads read inside the buffer again, "
                       "wrong data that bounds checking does not catch."}
