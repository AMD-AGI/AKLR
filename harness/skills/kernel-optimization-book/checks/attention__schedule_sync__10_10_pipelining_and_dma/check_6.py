"""attention/schedule_sync.md, section 10 "Pipelining and DMA", line 231:

"buffer_load ... lds hits the vL1D like a load to VGPRs (E53): workgroups of one CU re-reading a 4 or 16 KiB
footprint sent the TCP_TCC_READ_REQ of only the first reader, on both paths ... Judge request pressure by
TCP_TCC_READ_REQ, not by DMA instruction count."

E53 is a HIP probe that is not on this machine; vl1d/kernel.py is the same experiment in FlyDSL: 2048 one-wave
workgroups (8 per CU, all resident), each reading F bytes once by buffer_load_dwordx4 ... lds or into VGPRs, the
workgroups of a CU staggered by ~20 us; "shared" = all read the same F bytes, "own" = each its own. The ruler is
a profiler counter, not time: each configuration runs in its own process under
`rocprofv3 --pmc TCP_TCC_READ_REQ_sum`, and the counter of the second (warm-compiled) dispatch is read from its
CSV. The numbers E53 gives: 8192 shared / 65536 own at 4 KiB, 32768 / 262144 at 16 KiB, equal on both paths.
"""
import sys; sys.path.insert(0, "/exp")
import csv
import os
import subprocess
import tempfile
from pathlib import Path
import kbcheck as kb

META = {"order": "attention__schedule_sync__10_10_pipelining_and_dma", "page": "attention/schedule_sync.md",
        "statements": [231]}

HERE = Path(__file__).resolve().parent
CLAIMED = {("shared", 4096): 8192, ("own", 4096): 65536, ("shared", 16384): 32768, ("own", 16384): 262144}


def counter(path, mode, fbytes):
    out = Path(tempfile.mkdtemp(prefix="kb_pmc_"))
    env = dict(os.environ, KBCHECK_NO_TRACER="1")
    subprocess.run(["rocprofv3", "--pmc", "TCP_TCC_READ_REQ_sum", "-f", "csv", "-d", str(out), "-o", "pmc", "--",
                    sys.executable, str(HERE / "vl1d" / "kernel.py"), path, mode, str(fbytes)],
                   check=True, capture_output=True, text=True, env=env, cwd=str(HERE / "vl1d"))
    rows = []
    for f in out.rglob("*counter_collection.csv"):
        with open(f) as handle:
            rows += [r for r in csv.DictReader(handle) if "vl1d_probe" in r.get("Kernel_Name", "")
                     and r.get("Counter_Name") == "TCP_TCC_READ_REQ_sum"]
    if len(rows) < 2:
        raise RuntimeError(f"no counter rows for {path} {mode} {fbytes}: {list(out.rglob('*'))[:5]}")
    rows.sort(key=lambda r: int(r.get("Dispatch_Id", 0)))
    return float(rows[-1]["Counter_Value"])


def run():
    points = []
    kb.take_gpu()
    with kb.quiet():
        for fbytes in (4096, 16384):
            for mode in ("shared", "own"):
                for path in ("lds", "vgpr"):
                    value = counter(path, mode, fbytes)
                    place = {"op": "probe_vl1d_reuse", "bytes_per_workgroup": fbytes, "workgroups": 2048,
                             "workgroups_per_cu": 8, "footprint": mode,
                             "path": "buffer_load_dwordx4 ... lds" if path == "lds" else "buffer_load_dwordx4 to VGPRs"}
                    points.append(kb.value(place, [value], what="TCP_TCC_READ_REQ_sum", unit="requests",
                                           claimed=CLAIMED[(mode, fbytes)], tolerance_pct=10.0, line=231))
    # control: the first configuration read again in a fresh process: the counter's own repeatability
    with kb.quiet():
        again = counter("lds", "shared", 4096)
    points.append(kb.value({"op": "probe_vl1d_reuse", "bytes_per_workgroup": 4096, "workgroups": 2048,
                            "workgroups_per_cu": 8, "footprint": "shared", "path": "buffer_load_dwordx4 ... lds",
                            "repeat": 2}, [again], what="TCP_TCC_READ_REQ_sum", unit="requests", claimed=8192,
                           tolerance_pct=10.0, control=True, line=231))
    return {"points": points, "finding": "TCP->TCC read requests of LDS-DMA and VGPR loads with and without "
                                         "re-reading within a CU"}
