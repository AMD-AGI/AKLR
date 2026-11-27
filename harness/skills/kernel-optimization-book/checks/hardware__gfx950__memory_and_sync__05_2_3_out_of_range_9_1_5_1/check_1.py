"""hardware/gfx950/memory_and_sync.md, §2.3 Out of range (§9.1.5.1), lines 96 and 98:

  96: "The formula leaves the base and `soffset` out, but on gfx950 `soffset` counts: with a raw descriptor, an
       address raised past `num_records` only by `soffset` was out of range (loads returned 0, stores were dropped)"
       (E1: num_records N = 256 B or 1 KiB, voffset + immediate below N, soffset = 2N; load_dword/dwordx4 returned 0,
       the lds forms wrote 0, store_dword changed no word; twins with num_records 65536 read and wrote at 2N)
  98: "a `dwordx4` that straddles the end keeps its in-range dwords; on gfx950 a dword was in range only when all
       four of its bytes lay below `num_records`" (E5: one wave across the end, num_records 1000 and 1002, load
       dword..x4, stores, dwordx4 lds) -- and the manual's "format-* ... all or nothing" beside it.

Functional probes, not timings: oob.hip (built here with hipcc --genco, launched through ctypes HIP module calls,
card held with kb.card()) issues one hand-written MUBUF instruction per lane of one wave, raw descriptor (stride 0),
`offen`, SGPR soffset. src[i] = 1000 + i, so every in-range dword reads nonzero and its value names its byte
address; dst and LDS are pre-filled with -1. Every component of every lane is compared with two rules:
  rule "all 4 bytes": dword at byte b is in range iff soffset + voffset + 4c + 4 <= num_records   (the page)
  rule "start byte":  ... iff b < num_records                                                  (the alternative)
  rule "no soffset":  the manual's formula, soffset not counted                                (line 96's foil)
Each point is a kb.value: the number of components of the wave that did not behave as the page's rule says
(0 = the page holds at that place), with the counts the alternatives would leave in the extras.
"""
import ctypes
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "hardware__gfx950__memory_and_sync__05_2_3_out_of_range_9_1_5_1",
        "page": "hardware/gfx950/memory_and_sync.md", "statements": [96, 98]}
HERE = Path(__file__).resolve().parent
W3_RAW = 0x00020000                                         # data format 32, as aiter's raw buffers
W3_FMT4 = (14 << 15) | (4 << 12) | (4 | 5 << 3 | 6 << 6 | 7 << 9)   # 32_32_32_32 UINT, dst_sel xyzw
NCOMP = {"load_x1": 1, "load_x2": 2, "load_x3": 3, "load_x4": 4, "load_fmt_xyzw": 4, "store_x1": 1, "store_x2": 2,
         "store_x3": 3, "store_x4": 4, "load_x1_lds": 1, "load_x4_lds": 4}

_HIP = {}


def _module():
    if not _HIP:
        import torch
        torch.zeros(1, device="cuda")                      # the HIP context before the module is loaded
        hsaco = Path(tempfile.mkdtemp()) / "oob.hsaco"
        subprocess.run(["hipcc", "--genco", "--offload-arch=gfx950", "-O2", str(HERE / "oob.hip"), "-o", str(hsaco)],
                       check=True, capture_output=True)
        hip = ctypes.CDLL("/opt/rocm/lib/libamdhip64.so")
        mod = ctypes.c_void_p()
        assert hip.hipModuleLoad(ctypes.byref(mod), str(hsaco).encode()) == 0
        _HIP.update(hip=hip, mod=mod, funcs={})
    return _HIP


def probe(kernel, nr, vbase, vstep, soff, word3=W3_RAW, base_dwords=0):
    """Launch one wave; returns (per lane, per component) (byte address, observed, expected-if-in-range)."""
    import torch
    h = _module()
    hip = h["hip"]
    if kernel not in h["funcs"]:
        f = ctypes.c_void_p()
        assert hip.hipModuleGetFunction(ctypes.byref(f), h["mod"], kernel.encode()) == 0
        h["funcs"][kernel] = f
    size = 1 << 20
    src_all = torch.arange(size, dtype=torch.int32, device="cuda") + 1000
    dst_all = torch.full((size,), -1, dtype=torch.int32, device="cuda")
    src, dst = src_all[base_dwords:], dst_all[base_dwords:]
    out = torch.full((256,), -7, dtype=torch.int32, device="cuda")
    vals = [ctypes.c_void_p(src.data_ptr()), ctypes.c_void_p(dst.data_ptr()), ctypes.c_void_p(out.data_ptr()),
            ctypes.c_uint32(nr), ctypes.c_uint32(vbase), ctypes.c_uint32(vstep), ctypes.c_int32(soff),
            ctypes.c_uint32(word3)]
    args = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.byref(x), ctypes.c_void_p) for x in vals])
    with kb.card():
        torch.cuda.synchronize()
        assert hip.hipModuleLaunchKernel(h["funcs"][kernel], 1, 1, 1, 64, 1, 1, 0, None, args, None) == 0
        assert hip.hipDeviceSynchronize() == 0
    src_bytes = src.cpu().numpy().view("uint8")
    o, d = out.cpu().tolist(), dst.cpu().tolist()
    res = []
    for lane in range(64):
        for c in range(NCOMP[kernel]):
            rel = vbase + lane * vstep + 4 * c          # bytes from base, soffset not included
            addr = soff + rel
            if kernel.startswith("store"):
                want = 2000 + lane * 4 + c
                got = d[addr // 4] if addr % 4 == 0 and addr // 4 < len(d) else None
                kept = got == want
            else:
                want = int.from_bytes(bytes(src_bytes[addr:addr + 4]), "little", signed=True)
                got = o[lane * 4 + c]
                kept = got == want
            res.append({"lane": lane, "c": c, "rel": rel, "addr": addr, "got": got, "kept": kept,
                        "zero": got == 0, "untouched": got == -1})
    return res


def judge(res, nr, kernel):
    """Count components against each rule. For format loads the page (quoting the manual) says all or nothing per
    lane: the lane is kept iff all its components are in range by bytes."""
    def rule_bytes(r): return r["addr"] + 4 <= nr
    def rule_start(r): return r["addr"] < nr
    def rule_nosoff(r): return r["rel"] + 4 <= nr
    page = rule_bytes
    if kernel == "load_fmt_xyzw":
        lane_ok = {}
        for r in res:
            lane_ok[r["lane"]] = lane_ok.get(r["lane"], True) and rule_bytes(r)
        page = lambda r: lane_ok[r["lane"]]
    bad = sum(1 for r in res if r["kept"] != page(r))
    # out of range must read 0 (loads, lds) / leave -1 (stores)
    oob_wrong = sum(1 for r in res if not r["kept"] and not (r["untouched"] if kernel.startswith("store") else r["zero"]))
    return {"mismatch_page": bad, "mismatch_start_byte": sum(1 for r in res if r["kept"] != rule_start(r)),
            "mismatch_no_soffset": sum(1 for r in res if r["kept"] != rule_nosoff(r)),
            "mismatch_per_component_bytes": sum(1 for r in res if r["kept"] != rule_bytes(r)),
            "kept": sum(r["kept"] for r in res), "components": len(res), "oob_not_zero_or_dropped": oob_wrong,
            "out_of_range_values": sorted({r["got"] for r in res if not r["kept"]})[:4]}


# line 96: (kernel, num_records, vbase, vstep, soffset, original?)  soffset alone lifts the address past N
P96 = []
for k, step in (("load_x1", 4), ("load_x4", 4), ("store_x1", 4), ("store_x4", 4), ("load_x1_lds", 4),
                ("load_x4_lds", 4)):
    for n in (256, 1024):
        P96.append((k, n, 0, step if n == 256 else 16 if k.endswith("x4") or k.endswith("x4_lds") else 4, 2 * n,
                    n in (256, 1024) and k in ("load_x1", "load_x4", "store_x1", "load_x1_lds", "load_x4_lds")))
for k in ("load_x1", "load_x4", "store_x1"):
    P96.append((k, 65536, 0, 4, 2 * 65536, False))           # large N
    P96.append((k, 256, 0, 4, 128, False))                   # crossover: soffset N/2 puts lanes 32..63 past N
    P96.append((k, 1024, 512, 4, 384, False))                # voffset 512..767 + soffset 384: lanes >= 32 past N

# line 98: one wave across the end
P98 = []
for k, step in (("load_x1", 4), ("load_x2", 8), ("load_x3", 12), ("load_x4", 16), ("store_x1", 4), ("store_x2", 8),
                ("store_x4", 16), ("load_x4_lds", 16), ("load_x1_lds", 4), ("load_fmt_xyzw", 16)):
    for nr in (1000, 1001, 1002, 1003, 1004):
        # vbase puts the wave's 32nd lane at byte 1008, so the end falls inside lane 30 or 31's access
        P98.append((k, nr, 1008 - 32 * step, step, 0, nr in (1000, 1002) and k != "load_fmt_xyzw"))
for k in ("load_x4", "store_x4"):
    P98.append((k, 1002, 0, 16, 512, False))                 # the end reached through soffset
for k in ("load_x1", "load_x4"):
    P98.append((k, 1000, 2 if k == "load_x4" else 882, 16 if k == "load_x4" else 4, 0, False))   # unaligned voffset across the end


def run():
    points, summary = [], {}
    # control: twin of the line-96 probe with num_records 65536, so the same addresses are in range
    for k in ("load_x1", "store_x1"):
        res = probe(k, 65536, 0, 4, 512)
        j = judge(res, 65536, k)
        points.append(kb.value({"op": "mubuf_range", "line": 96, "kernel": k, "num_records": 65536, "vbase": 0,
                                "vstep": 4, "soffset": 512}, [float(j["mismatch_page"])],
                               what=f"{k}: components off the all-4-bytes rule (twin, all in range)", unit="components",
                               line=96, control=True, **j))
    for line, plist, word in ((96, P96, "soffset counts"), (98, P98, "all 4 bytes below num_records")):
        for k, nr, vb, vs, so, orig in plist:
            res = probe(k, nr, vb, vs, so, W3_FMT4 if k == "load_fmt_xyzw" else W3_RAW)
            j = judge(res, nr, k)
            place = {"op": "mubuf_range", "line": line, "kernel": k, "num_records": nr, "vbase": vb, "vstep": vs,
                     "soffset": so}
            points.append(kb.value(place, [float(j["mismatch_page"])],
                                   what=f"{k}: components off the rule '{word}'", unit="components",
                                   line=line, original=orig, **j))
            summary.setdefault(line, []).append(j["mismatch_page"])
    finding = (f"components off the page's rule summed over places: line 96 {sum(summary[96])} of "
               f"{len(summary[96])} places, line 98 {sum(summary[98])} of {len(summary[98])} places")
    return {"points": points, "finding": finding}


if __name__ == "__main__":
    import json
    r = run()
    for p in r["points"]:
        print(json.dumps({k: p[k] for k in ("place", "median", "kept", "components", "mismatch_start_byte",
                                             "mismatch_no_soffset", "mismatch_per_component_bytes",
                                             "oob_not_zero_or_dropped", "out_of_range_values")}))
    print(r["finding"])
