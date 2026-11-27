"""hardware/gfx950/memory_and_sync.md, section "3. Loading into LDS directly" (unmarked statements, no evidence ids):

line 155: "GLOBAL/SCRATCH (ch10 §10.3): LDS_ADDR = LDSbase(hw alloc) + LDSoffset(M0[17:2] * 4) + INST.OFFSET +
  ThreadID*4 (DWORDX1), ... + ThreadID*16 (DWORDX4). ... How a negative 13-bit INST.OFFSET acts on the LDS side is
  not stated."
line 159: "The LDS side is lane-linear: lane i writes at +4·i (or +16·i) from the wave-uniform M0 + immediate, so a
  dword load fills a contiguous 256 B block and an x4 load a contiguous 1 KiB block; an x3 load uses the same
  16-byte stride but skips every fourth dword. Per-lane freedom exists only on the memory side, and the immediate
  moves the LDS and the memory address together."
line 165: "Clamping. 'the return data must not be written outside the LDS space allocated to this wave' ...
  'masks off EXEC bits of threads that would go out of range.' The memory side clamps like any buffer fetch."

These are functional statements, not timings: the check builds small HIP probes (lds_probe/*.hip, compiled with
hipcc for gfx950 at run time), runs global_load_lds_dword{,x3,x4} and buffer_load_dword{,x4} lds on one wave with
a reversed per-lane memory permutation, dumps the LDS and counts. Every point is a kb.value with unit "count" or
"bytes"; the control is the layout probe run twice (it must give the same dump).
"""
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

META = {"order": "hardware__gfx950__memory_and_sync__08_3_loading_into_lds_directly",
        "page": "hardware/gfx950/memory_and_sync.md", "statements": [155, 159, 165]}
HERE = Path(__file__).resolve().parent / "lds_probe"
SEN = 0xDEAD0000


def _build(name):
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    out = Path(tempfile.mkdtemp(prefix="ldsprobe_")) / f"{name}.so"
    subprocess.run([hipcc, "--offload-arch=gfx950", "-O2", "-shared", "-fPIC", str(HERE / f"{name}.hip"), "-o",
                    str(out)], check=True, capture_output=True)
    return ctypes.CDLL(str(out))


def _val(place, x, *, what, claimed, **extra):
    """kb.value, but a claimed 0 is put in the text (kbcheck's verdict cannot print a percentage off zero)."""
    if claimed == 0:
        return kb.value(place, [x], what=what + " (the page implies 0)", claimed=None, expected=0, **extra)
    return kb.value(place, [x], what=what, claimed=claimed, **extra)


def _p(t):
    return ctypes.c_void_p(t.data_ptr())


def run():
    import torch
    points = []
    lay, clamp, mubuf = _build("layout"), _build("clamp"), _build("mubuf")

    # ---- layout (lines 155, 159): src pointer = base + 64 dwords, lane i reads dwords [(63-i)*4, +SIZE) of it
    rev = torch.tensor(list(range(63, -1, -1)), dtype=torch.int32, device="cuda")
    src = torch.arange(8192, dtype=torch.int32, device="cuda")       # value = its dword index
    M0_DW = 128                                                          # M0 = 512 B

    def layout(fn):
        out = torch.zeros(1024, dtype=torch.int32, device="cuda")
        getattr(lay, fn)(ctypes.c_void_p(src.data_ptr() + 4 * 64), _p(rev), _p(out), ctypes.c_int(M0_DW),
                         ctypes.c_uint(SEN), ctypes.c_int(1))
        torch.cuda.synchronize()
        return [int(v) & 0xFFFFFFFF for v in out.cpu().tolist()]

    for fn, size, imm in (("d1_o0", 4, 0), ("d4_o0", 16, 0), ("d3_o0", 12, 0), ("d4_p64", 16, 64),
                          ("d4_m64", 16, -64), ("d1_p64", 4, 64), ("d1_m64", 4, -64)):
        o = layout(fn)
        written = [i for i, v in enumerate(o) if (v >> 16) != 0xDEAD]
        ndw = size // 4
        # expected per the page: LDS dword M0/4 + imm/4 + lane*stride + j holds memory dword 64 + (63-lane)*4 + imm/4 + j
        stride = 1 if size == 4 else 4
        expect = {}
        for lane in range(64):
            for j in range(ndw):
                expect[M0_DW + imm // 4 + lane * stride + j] = 64 + (63 - lane) * 4 + imm // 4 + j
        placed = sum(1 for i, v in expect.items() if o[i] == v)
        stray = sum(1 for i in written if i not in expect)
        place = {"op": "global_load_lds", "bytes_per_lane": size, "inst_offset": imm, "m0_bytes": 4 * M0_DW,
                 "lane_to_memory": "reversed"}
        points.append(kb.value(place, [placed], what="LDS dwords holding what lane-linear M0+imm+lane*stride "
                               "predicts (memory side moved by the same imm)", claimed=64 * ndw, unit="count",
                               line=159))
        points.append(_val(place, stray, what="LDS dwords written outside that block", claimed=0, unit="count",
                           line=159))
        points.append(kb.value(place, [len(written)], what="LDS dwords written by one wave", claimed=64 * ndw,
                               unit="count", line=159))
        span = 4 * (max(written) - min(written) + 1)
        points.append(kb.value(place, [span], what="LDS bytes spanned by the write",
                               claimed={4: 256, 12: 1020, 16: 1024}[size], unit="bytes", line=159))
        if imm:
            points.append(kb.value(place, [4 * (min(written) - M0_DW)], what="LDS shift of the block by the "
                                   "immediate, bytes", claimed=imm, unit="bytes", line=155))
    again = layout("d4_m64")
    points.append(_val({"op": "global_load_lds", "bytes_per_lane": 16, "inst_offset": -64, "m0_bytes": 512,
                        "lane_to_memory": "reversed"}, sum(a != b for a, b in zip(layout("d4_m64"), again)),
                           what="control: dwords differing between two runs of the same probe", claimed=0,
                           unit="count", control=True, line=159))

    # ---- LDS-side clamp (line 165): dynamic LDS of `alloc` bytes, x4 DMA at M0 bytes, dump 2048 dwords. LDS past
    # the requested size keeps whatever an earlier launch left there, so each launch's source carries its own tag
    # in bits 31:20 and only dwords with this launch's tag count as written by it.
    tags = iter(range(1, 0xD00))

    def clamped(fn, m0, alloc, ndump=2048, blocks=1, sleep=0):
        tag = next(tags)
        csrc = (torch.arange(1024 * 256 + 2048, dtype=torch.int32, device="cuda") + 1) | (tag << 20)
        out = torch.zeros(blocks * ndump, dtype=torch.int32, device="cuda")
        getattr(clamp, fn)(_p(csrc), _p(out), ctypes.c_int(m0), ctypes.c_uint(SEN), ctypes.c_int(alloc),
                           ctypes.c_int(ndump), ctypes.c_int(blocks), ctypes.c_int(sleep))
        torch.cuda.synchronize()
        return out.cpu().view(blocks, ndump), tag

    for alloc, m0 in ((4096, 3584), (4096, 4096), (4096, 4608), (4096, 8192), (4096, 65536), (4352, 4352),
                      (5120, 4608), (5120, 5120)):
        dump, tag = clamped("c4", m0, alloc)
        o = [int(v) & 0xFFFFFFFF for v in dump[0].tolist()]
        dma = [i for i, v in enumerate(o) if (v >> 20) == tag]
        granule_end = -(-alloc // 1280) * 1280
        want = max(0, min(1024, granule_end - m0)) // 4
        place = {"op": "global_load_lds", "bytes_per_lane": 16, "lds_request_bytes": alloc, "m0_bytes": m0}
        points.append(_val(place, len(dma), what="LDS dwords the wave wrote (prediction: lanes inside the "
                           "allocation rounded up to 1280 B)", claimed=want, unit="count", line=165))
        points.append(kb.value(place, [4 * (max(dma) + 1) if dma else 0], what="end of the highest LDS byte "
                               "written", unit="bytes", line=165))
    blocks = 4096
    o, _ = clamped("c4", 4096, 4096, ndump=1024, blocks=blocks, sleep=20)
    ids = torch.arange(blocks, dtype=torch.int64).view(-1, 1)
    foreign = int(((o.to(torch.int64) & 0xFFFFFFFF) != (SEN ^ ids)).any(dim=1).sum())
    points.append(_val({"op": "global_load_lds", "bytes_per_lane": 16, "lds_request_bytes": 4096,
                        "m0_bytes": 4096, "blocks": blocks},
                       foreign, what="blocks whose own 4 KiB LDS holds data not their own after every block "
                           "DMAs past its allocation", claimed=0, unit="count", line=165))

    # ---- memory-side clamp of MUBUF (line 165): raw buffer, lane i at voffset i*SIZE, num_records bytes
    for fn, size in (("b1", 4), ("b4", 16)):
        for nr in (64 * size, 32 * size, 32 * size + 4, 0):
            msrc = torch.arange(4096, dtype=torch.int32, device="cuda") + 1
            out = torch.zeros(1024, dtype=torch.int32, device="cuda")
            getattr(mubuf, fn)(_p(msrc), _p(out), ctypes.c_int(nr), ctypes.c_uint(SEN), ctypes.c_int(1))
            torch.cuda.synchronize()
            o = [int(v) & 0xFFFFFFFF for v in out.tolist()]
            place = {"op": "buffer_load_lds", "bytes_per_lane": size, "num_records": nr}
            points.append(_val(place, sum(1 for v in o if v not in (0, SEN)), what="LDS dwords holding "
                                   "memory data (dwords inside num_records)", claimed=nr // 4, unit="count",
                                   line=165))
            points.append(_val(place, sum(1 for v in o if v == 0), what="LDS dwords written as zero by "
                                   "lanes past num_records (written, not masked)", claimed=64 * size // 4 - nr // 4,
                                   unit="count", line=165))
    # ---- LDS-side clamp of MUBUF buffer_load_dwordx4 lds (line 165: the ch03 quote is about buffer-to-LDS)
    for alloc, m0 in ((4096, 3584), (4096, 4608), (4096, 8192), (5120, 5120)):
        tag = next(tags)
        msrc = (torch.arange(4096, dtype=torch.int32, device="cuda") + 1) | (tag << 20)
        out = torch.zeros(2048, dtype=torch.int32, device="cuda")
        mubuf.bm4(_p(msrc), _p(out), ctypes.c_int(m0), ctypes.c_uint(SEN), ctypes.c_int(alloc), ctypes.c_int(2048))
        torch.cuda.synchronize()
        dma = [i for i, v in enumerate(out.tolist()) if ((int(v) & 0xFFFFFFFF) >> 20) == tag]
        want = max(0, min(1024, -(-alloc // 1280) * 1280 - m0)) // 4
        place = {"op": "buffer_load_lds", "bytes_per_lane": 16, "lds_request_bytes": alloc, "m0_bytes": m0}
        points.append(_val(place, len(dma), what="LDS dwords the wave wrote (prediction: lanes inside the "
                           "allocation rounded up to 1280 B)", claimed=want, unit="count", line=165))
    return {"points": points, "finding": (
        "global_load_lds_dword/x3/x4 write lane-linearly (256 B, 1 KiB, x3 skips each 4th dword) at M0+imm "
        "whatever the per-lane memory address; a negative imm moves the LDS block and the memory address back "
        "together; lanes past the LDS allocation (rounded up to 1280 B, not the requested size) write nothing, "
        "no wrap, no neighbour corruption; MUBUF lanes past num_records write zeros into LDS (per dword).")}
