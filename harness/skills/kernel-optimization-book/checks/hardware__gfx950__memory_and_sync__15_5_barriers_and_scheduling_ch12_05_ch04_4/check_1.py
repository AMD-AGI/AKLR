"""memory_and_sync.md line 246 (section 5, S_BARRIER, no evidence id: quoted from the ISA, ch12_05):
"If some waves in the threadgroup have already terminated, this waits on only the surviving waves."
"Barrier instructions do not wait for any counters to go to zero before issuing. If the barrier is being used to
protect an outstanding memory operation use the appropriate S_WAITCNT instruction before the barrier."

Functional tests on raw s_barrier (inline asm, so the compiler adds no s_waitcnt; barrier.hip):
 - early_exit: waves 1..3 of a 256-thread group sleep, then exit without a barrier; wave 0 reaches s_barrier at
   once. The time wave 0 stands at the barrier (s_memrealtime) shows whether it is released when the others end.
 - race_nowait / race_wait: wave 0 issues 16 global stores per lane, then s_barrier without / with
   s_waitcnt vmcnt(0); wave 1 passes the barrier and reads the last line: the share of stale reads.
 - lds_nowait / lds_wait: the same with 16 ds_write_b32 and s_waitcnt lgkmcnt(0).
 - load_nowait / load_wait: wave 0 issues 16 global loads per lane of lines in no cache (256 groups, one per CU; a fresh 128 MiB region
   of a 2 GiB buffer per launch), then s_barrier without / with s_waitcnt vmcnt(0); wave 1 records its time at the
   barrier. If the barrier waited for the counters both arms would hold wave 1 for the loads' latency.
Readings are counts and s_memrealtime ticks, not AKLR's kernel-time ruler: the statement is about ordering, which
that ruler does not see. Launches are made with the card held and the pad quiet (kb.card / kb.quiet).
"""
import ctypes
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "hardware__gfx950__memory_and_sync__15_5_barriers_and_scheduling_ch12_05_ch04_4",
        "page": "hardware/gfx950/memory_and_sync.md", "statements": [246]}
HERE = os.path.dirname(os.path.abspath(__file__))
NSTORE = 16
LOAD_BLOCKS = 256  # one group per CU: the loads issue without back-pressure


def _module():
    import torch
    out = tempfile.mkdtemp()
    bundle, co = os.path.join(out, "b.bundle"), os.path.join(out, "b.co")
    subprocess.run(["hipcc", "--genco", "--offload-arch=gfx950", "-O3", os.path.join(HERE, "barrier.hip"),
                    "-o", bundle], check=True)
    subprocess.run(["/opt/rocm/llvm/bin/clang-offload-bundler", "--unbundle", "--type=o", "--input=" + bundle,
                    "--targets=hipv4-amdgcn-amd-amdhsa--gfx950", "--output=" + co], check=True)
    torch.zeros(1, device="cuda")
    hip = ctypes.CDLL("libamdhip64.so")
    mod = ctypes.c_void_p()
    assert hip.hipModuleLoad(ctypes.byref(mod), co.encode()) == 0
    funcs = {}
    for name in ("race_nowait", "race_wait", "lds_nowait", "lds_wait", "early_exit", "load_nowait", "load_wait"):
        f = ctypes.c_void_p()
        assert hip.hipModuleGetFunction(ctypes.byref(f), mod, name.encode()) == 0
        funcs[name] = f

    def launch(name, grid, block, *args):
        holders = [a if isinstance(a, ctypes._SimpleCData) else ctypes.c_void_p(a) for a in args]
        params = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holders])
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        rc = hip.hipModuleLaunchKernel(funcs[name], grid, 1, 1, block, 1, 1, 0, stream, params, None)
        assert rc == 0, rc
    return launch


def run():
    import torch
    launch = _module()
    points = []
    blocks, launches, readings = 2048, 40, 5
    buf = torch.zeros(blocks * NSTORE * 64 * 16, dtype=torch.int32, device="cuda")
    stale = torch.zeros(1, dtype=torch.int32, device="cuda")
    found = {}
    with kb.card(), kb.quiet():
        # stale-read share, percent of wave-1 reads, per reading of `launches` launches
        for name, cnt in (("race_nowait", "vmcnt"), ("race_wait", "vmcnt"), ("lds_nowait", "lgkmcnt"),
                          ("lds_wait", "lgkmcnt")):
            shares = []
            for r in range(readings):
                stale.zero_()
                for i in range(launches):
                    magic = ctypes.c_uint32(1 + r * launches + i + (hash(name) & 0xffff) * 4096)
                    if name.startswith("race"):
                        launch(name, blocks, 128, buf.data_ptr(), stale.data_ptr(), magic)
                    else:
                        launch(name, blocks, 128, stale.data_ptr(), magic)
                torch.cuda.synchronize()
                shares.append(100.0 * stale.item() / (blocks * 64 * launches))
            found[name] = shares
            mem = "global stores" if name.startswith("race") else "ds_write_b32"
            wait = "s_waitcnt %s(0) before s_barrier" % cnt if name.endswith("_wait") else "no s_waitcnt before s_barrier"
            points.append(kb.value({"op": "s_barrier", "memory": mem, "arm": wait, "stores_per_lane": NSTORE},
                                   shares, what="stale reads after the barrier, % of reads", unit="%",
                                   line=246,
                                   original=True))
        # early exit: wave 0's wait at the barrier, us (s_memrealtime is 100 MHz), against the others' sleep
        out = torch.zeros(1024, dtype=torch.int64, device="cuda")
        waits = {}
        for sleeps in (0, 10, 40):
            per = []
            for r in range(readings):
                launch("early_exit", 1024, 256, out.data_ptr(), ctypes.c_int(sleeps))
                torch.cuda.synchronize()
                per.append(float(out.double().median().item()) / 100.0)
            waits[sleeps] = per
            points.append(kb.value({"op": "s_barrier", "case": "waves 1-3 sleep then exit, no barrier",
                                    "s_sleep_127_count": sleeps}, per,
                                   what="wave 0 time at s_barrier, us", unit="us", line=246, original=True))
        # counters: wave 1's time at the barrier while wave 0 has 16 HBM loads outstanding
        region = 2048 * NSTORE * 64 * 16
        src = torch.ones(16 * region, dtype=torch.int32, device="cuda")
        sink = torch.zeros(1, dtype=torch.int32, device="cuda")
        out2 = torch.zeros(2048, dtype=torch.int64, device="cuda")
        loads, k = {}, 0
        for r in range(readings):
            for name in ("load_nowait", "load_wait"):
                launch(name, LOAD_BLOCKS, 128, src.data_ptr() + 4 * region * (k % 16), sink.data_ptr(), out2.data_ptr())
                k += 1
                torch.cuda.synchronize()
                loads.setdefault(name, []).append(float(out2[:LOAD_BLOCKS].double().median().item()) / 100.0)
        for name in ("load_nowait", "load_wait"):
            arm = "s_waitcnt vmcnt(0) before s_barrier" if name == "load_wait" else "no s_waitcnt before s_barrier"
            points.append(kb.value({"op": "s_barrier", "case": "other wave has 16 HBM loads per lane outstanding",
                                    "arm": arm}, loads[name], what="waiting wave's time at s_barrier, us",
                                   unit="us", line=246, original=True))
        points.append(kb.point({"op": "s_barrier", "case": "other wave has 16 HBM loads per lane outstanding"},
                               loads["load_nowait"], loads["load_wait"],
                               labels=("no s_waitcnt before s_barrier", "s_waitcnt vmcnt(0) before s_barrier"),
                               claim="a", line=246, original=True))
        del src
        # control: the same arm (early_exit, 10 sleeps) read twice
        again = []
        for r in range(readings):
            launch("early_exit", 1024, 256, out.data_ptr(), ctypes.c_int(10))
            torch.cuda.synchronize()
            again.append(float(out.double().median().item()) / 100.0)
    points.append(kb.point({"op": "s_barrier", "case": "early exit control", "s_sleep_127_count": 10},
                           waits[10], again, labels=("early_exit 10 sleeps", "early_exit 10 sleeps again"),
                           control=True, line=246))
    med = lambda v: sorted(v)[len(v) // 2]
    finding = ("stale reads %%: global no-wait %.3g, wait %.3g; LDS no-wait %.3g, wait %.3g; barrier wait us at "
               "0/10/40 sleeps of exiting waves: %.2f/%.2f/%.2f (kernel completed, no hang); waiting wave at barrier us, loads outstanding: no-wait %.2f, vmcnt(0) %.2f" % (
                   med(found["race_nowait"]), med(found["race_wait"]), med(found["lds_nowait"]),
                   med(found["lds_wait"]), med(waits[0]), med(waits[10]), med(waits[40]),
                   med(loads["load_nowait"]), med(loads["load_wait"])))
    return {"points": points, "finding": finding}


if __name__ == "__main__":
    print(run())
