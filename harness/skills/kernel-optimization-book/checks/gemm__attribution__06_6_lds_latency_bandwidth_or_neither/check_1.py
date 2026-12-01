"""gemm/attribution.md, section 6 "LDS: latency, bandwidth, or neither", line 142 (E22, E43):

"`SQ_WAIT_INST_LDS` counts dependent waits. Co-resident waves can hide them, so a high value is not proof that
LDS bounds the kernel. (E22) An attention kernel with 81% of its cycle budget in LDS waits gained 0.0% in each of
three probes that cut one LDS read stream by 17-33%. Decide with a halve-the-reads probe and ISA counts.
`SQ_LDS_IDX_ACTIVE` over `SQ_VALU_MFMA_BUSY_CYCLES` follows the LDS-to-MFMA instruction mix and reads the same for
a saturated port and an idle one. Divided by CU-cycles instead (`GRBM_GUI_ACTIVE` x CUs, as rocprof's `LdsUtil`),
`SQ_LDS_IDX_ACTIVE` tracked the port load in a microbenchmark (E43)."

E22's kernel (gpt-oss fused flash-attention backward) is in no repository here. The relations are measured on the
microbenchmark in ldsbench/lds.hip (inline asm: R ds_read_b128 per loop, s_waitcnt lgkmcnt(0), M dependent
v_mfma_f32_16x16x32_bf16, optional s_sleep; 256-thread blocks, 1 or 8 blocks per CU = 1 or 8 waves per SIMD).
Times: kbcheck's ruler (time_arms on the kernel launched through ctypes on torch's stream). Counters: a second ruler
built here: rocprofv3 --pmc on ldsbench/lds_exe (same source, same launch), run with the card held and the pad quiet.
Port load of a variant = (its reads / 8) x t(pure-read loop r8_m0 at 8 waves/SIMD, scaled to the variant's wave
count) / t(variant): the saturated pure-read loop is the port's capacity.
SQ_WAIT_INST_LDS on this stack (rocprofv3-avail): 'wave-cycles spent waiting for LDS instruction issue', not for
LDS data; SQ_WAIT_ANY is read beside it.
"""
import csv
import ctypes
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__attribution__06_6_lds_latency_bandwidth_or_neither", "page": "gemm/attribution.md",
        "statements": [142]}
HERE = Path(__file__).resolve().parent
BENCH = HERE / "ldsbench"
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
ITERS = 400
COUNTERS = ["SQ_WAIT_ANY", "SQ_WAIT_INST_LDS", "SQ_WAVE_CYCLES", "SQ_LDS_IDX_ACTIVE", "SQ_VALU_MFMA_BUSY_CYCLES", "GRBM_GUI_ACTIVE"]


def build():
    so, exe = BENCH / "liblds.so", BENCH / "lds_exe"
    src = BENCH / "lds.hip"
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        subprocess.run([hipcc, "--offload-arch=gfx950", "-O3", "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
    if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
        subprocess.run([hipcc, "--offload-arch=gfx950", "-O3", "-DBENCH_MAIN", str(src), "-o", str(exe)], check=True)
    return so, exe


def counters(exe, variant, bpc):
    """rocprofv3 counters of one dispatch (the last of 4) of the variant; card held by this process, pad quiet."""
    rocprof = shutil.which("rocprofv3") or "/opt/rocm/bin/rocprofv3"
    with tempfile.TemporaryDirectory() as tmp:
        with kb.quiet(timeout=60):
            subprocess.run([rocprof, "--pmc", *COUNTERS, "-d", tmp, "-o", "run", "--output-format", "csv", "--",
                            str(exe), variant, str(bpc), str(ITERS)], check=True, capture_output=True)
        path = next(Path(tmp).rglob("*counter_collection.csv"))
        rows = list(csv.DictReader(path.open()))
    last = max(int(r["Dispatch_Id"]) for r in rows)
    out = {}
    for r in rows:
        if int(r["Dispatch_Id"]) == last:
            out[r["Counter_Name"]] = out.get(r["Counter_Name"], 0.0) + float(r["Counter_Value"])
    cu_cycles = out["GRBM_GUI_ACTIVE"] / 8 * 256      # 8 XCDs report GRBM, 256 CUs
    return {"wait_lds_frac": out["SQ_WAIT_INST_LDS"] / out["SQ_WAVE_CYCLES"],
            "wait_any_frac": out["SQ_WAIT_ANY"] / out["SQ_WAVE_CYCLES"],
            "lds_over_mfma": out["SQ_LDS_IDX_ACTIVE"] / out["SQ_VALU_MFMA_BUSY_CYCLES"] if out["SQ_VALU_MFMA_BUSY_CYCLES"] else None,
            "lds_util": out["SQ_LDS_IDX_ACTIVE"] / cu_cycles, **out}


def spearman(x, y):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for k, i in enumerate(order):
            r[i] = float(k)
        return r
    rx, ry = rank(x), rank(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den


def run():
    import torch
    so, exe = build()
    lib = ctypes.CDLL(str(so))
    lib.variant_name.restype = ctypes.c_char_p
    index = {lib.variant_name(i).decode(): i for i in range(lib.n_variants())}
    out = torch.empty(256 * 16 * 256, dtype=torch.float32, device="cuda")
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": 1}]))   # only its clock (flush + graph timer) is used

    def arm(name, bpc):
        v = index[name]
        return lambda: lib.launch(v, ctypes.c_void_p(out.data_ptr()), bpc, ITERS,
                                  ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))

    for name in index:                                                # every variant runs before it is timed
        assert lib.launch(index[name], ctypes.c_void_p(out.data_ptr()), 1, 4,
                          ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)) == 0
    torch.cuda.synchronize()
    assert torch.isfinite(out[:256 * 256]).all()

    points, info = [], {}
    # per occupancy: one time_arms call over the variants of that occupancy (paired rounds)
    sets = {8: ["r8_m0_s0", "r8_m2_s0", "r4_m2_s0", "r8_m2_s32", "r2_m16_s0", "r1_m16_s0", "r4_m16_s0",
                "r2_m8_s0", "r1_m8_s0"],
            1: ["r8_m0_s0", "r8_m2_s0", "r4_m2_s0", "r2_m16_s0", "r1_m16_s0", "r2_m8_s0", "r1_m8_s0"]}
    times = {}
    for bpc, names in sets.items():
        arms = {n: arm(n, bpc) for n in names}
        if bpc == 8:
            arms["r8_m2_s0 (again)"] = arm("r8_m2_s0", bpc)
        times[bpc] = kb.time_arms(task, arms, rounds=16)
        for n in names:
            info[(n, bpc)] = counters(exe, n, bpc)

    def place(r, m, bpc, sleep=0):
        return {"op": "lds_microbench", "lds_reads_per_loop": r, "mfma_per_loop": m, "waves_per_simd": bpc,
                "s_sleep": sleep}

    t8 = times[8]
    points.append(kb.point(place(8, 2, 8), t8["r8_m2_s0"], t8["r8_m2_s0 (again)"],
                           labels=("8 ds_read + 2 MFMA", "same kernel, second label"), control=True, line=142))
    # halve-the-reads probes: (full, halved, mfma) per occupancy; claim 'tie' where the LDS-wait share is high but
    # the loop is MFMA-bound (the statement's case), None elsewhere (the statement says nothing there)
    for bpc in (8, 1):
        t = times[bpc]
        for full, half, r, m in (("r8_m2_s0", "r4_m2_s0", 8, 2), ("r2_m16_s0", "r1_m16_s0", 2, 16),
                                 ("r2_m8_s0", "r1_m8_s0", 2, 8)):
            c = info[(full, bpc)]
            points.append(kb.point(dict(place(r, m, bpc), probe=f"halve reads {r}->{r // 2}"), t[half], t[full],
                                   labels=(f"{r // 2} ds_read + {m} MFMA (halved reads)", f"{r} ds_read + {m} MFMA"),
                                   claim=None, line=142, wait_lds_frac=c["wait_lds_frac"],
                                   wait_lds_frac_halved=info[(half, bpc)]["wait_lds_frac"],
                                   wait_any_frac=c["wait_any_frac"],
                                   lds_util=c["lds_util"]))
    # counter readings (second ruler), with the port load from kbcheck times
    loads, ratios, utils = [], [], []
    for (n, bpc), c in info.items():
        r = int(n.split("_")[0][1:])
        if r == 0 or n == "r8_m0_s0":
            continue
        # the port's capacity: the pure-read loop at 8 waves/SIMD (saturated); 1 wave/SIMD does 1/8 of its work
        t_pure = statistics.median(times[8]["r8_m0_s0"]) * bpc / 8
        load = (r / 8) * t_pure / statistics.median(times[bpc][n])
        m, s = int(n.split("_")[1][1:]), int(n.split("_")[2][1:])
        p = place(r, m, bpc, s)
        points.append(kb.value(p, [c["wait_lds_frac"]], what="SQ_WAIT_INST_LDS / SQ_WAVE_CYCLES", unit="ratio",
                               line=142))
        points.append(kb.value(p, [c["wait_any_frac"]], what="SQ_WAIT_ANY / SQ_WAVE_CYCLES", unit="ratio",
                               line=142))
        points.append(kb.value(p, [c["lds_over_mfma"]], what="SQ_LDS_IDX_ACTIVE / SQ_VALU_MFMA_BUSY_CYCLES",
                               unit="ratio", claimed=1.0 if (r, m) == (8, 2) else None, line=142,
                               original=(r, m, bpc) == (8, 2, 8)))
        points.append(kb.value(p, [c["lds_util"]], what="SQ_LDS_IDX_ACTIVE / (GRBM_GUI_ACTIVE/8 x 256)", unit="ratio",
                               line=142))
        points.append(kb.value(p, [load], what="LDS port load (time of the pure-read loop scaled to these reads / time)",
                               unit="ratio", line=142))
        loads.append(load); ratios.append(c["lds_over_mfma"]); utils.append(c["lds_util"])
    allp = {"op": "lds_microbench", "variants": len(loads)}
    points.append(kb.value(allp, [spearman(loads, ratios)], what="rank correlation of LDS/MFMA ratio with port load",
                           unit="ratio", claimed=0.44, line=142))
    points.append(kb.value(allp, [spearman(loads, utils)], what="rank correlation of LdsUtil with port load",
                           unit="ratio", claimed=1.0, line=142))
    return {"points": points, "finding": "see points: halve-the-reads gains vs SQ_WAIT_INST_LDS share, and which "
                                         "LDS counter normalisation follows the port load"}
