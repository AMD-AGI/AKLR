"""gemm/measurement.md section 3 "Warmup, clocks and load", line 102.

line 102 (E34): "Record sclk per arm, derived from long dispatches only. `GRBM_GUI_ACTIVE / 8 XCDs / duration` read
  4-7% above the in-kernel clock on dispatches of 0.17-20 ms but 1.6x it at 15 us, and a profiled run clocked up to 9%
  higher than an unprofiled one; `rocm-smi` between batches reads the DPM clock of that moment, 5-35% above the
  in-kernel clock 0.1 s after a batch. Two arms at different clocks are two machines, not two kernels."

The GRBM_GUI_ACTIVE part needs rocprofv3 counters, which hang on any torch process in this container: not measured.
Measured: E34's rocm-smi part. A full-card HIP VALU kernel and a bf16 MFMA kernel (clk/clk.hip, each 1024 blocks of 256 threads, built with
hipcc --genco, launched through hipModuleLaunchKernel on torch's stream) records per block its s_memtime (clock64)
and s_memrealtime (wall_clock64, 100 MHz) deltas; in-kernel sclk = median over blocks of dclock / dwall * 100 MHz.
Inside a kbcheck quiet block (pad and worker stopped): a batch of ~200 ms of these dispatches (each ~LEN ms), a
0.1 s sleep, then `rocm-smi --showclocks` (sclk line); also the sclk rocm-smi reports right after the GPU sat idle
3 s, and the dispatch's event-pair duration against its s_memrealtime duration (the 100 MHz assumption).
"""
import ctypes, re, statistics, subprocess, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__measurement__03_3_warmup_clocks_and_load", "page": "gemm/measurement.md",
        "statements": [102]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1280_k7168/67a621bfd7700a60.json"
BLOCKS = 1024
REPS = 4


def build():
    hip = ctypes.CDLL([l.split()[-1] for l in open("/proc/self/maps") if "libamdhip64" in l][0])
    out = str(Path(tempfile.mkdtemp(prefix="kbclk_")) / "clk.co")
    subprocess.run(["hipcc", "--genco", "--offload-arch=gfx950", "-O3", str(HERE / "clk" / "clk.hip"), "-o", out],
                   check=True, capture_output=True)
    mod = ctypes.c_void_p()
    assert hip.hipModuleLoad(ctypes.byref(mod), out.encode()) == 0
    fns = {}
    for name in ("clk", "clk_mfma"):
        fn = ctypes.c_void_p()
        assert hip.hipModuleGetFunction(ctypes.byref(fn), mod, name.encode()) == 0
        fns[name] = fn
    return hip, fns


def smi_sclk():
    text = subprocess.run(["rocm-smi", "--showclocks"], capture_output=True, text=True, timeout=60).stdout
    m = re.search(r"sclk clock level:\s*\S+\s*\((\d+)Mhz\)", text)
    return float(m.group(1)) if m else float("nan")


def run():
    import torch
    points = []
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": 64}]))
    hip, fns = build()
    out = torch.empty(BLOCKS, device="cuda", dtype=torch.float32)
    stamps = torch.zeros(2 * BLOCKS, device="cuda", dtype=torch.int64)

    def launch(fn, iters):
        it = ctypes.c_int(iters)
        args = [ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(stamps.data_ptr()), it]
        arr = (ctypes.c_void_p * 3)(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args])
        st = torch.cuda.current_stream().cuda_stream
        assert hip.hipModuleLaunchKernel(fn, BLOCKS, 1, 1, 256, 1, 1, 0, ctypes.c_void_p(st), arr, None) == 0

    def in_kernel_mhz():
        st = stamps.view(BLOCKS, 2).double().cpu()
        return float(statistics.median((st[:, 0] / st[:, 1] * 100.0).tolist()))

    for name, what in (("clk", "full-card HIP VALU FMA loop"), ("clk_mfma", "full-card HIP bf16 MFMA loop")):
        fn = fns[name]
        with kb.card(), kb.quiet():
            launch(fn, 1000); torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); launch(fn, 20000); e1.record(); torch.cuda.synchronize()
            iters = int(20000 * 10.0 / e0.elapsed_time(e1))  # ~10 ms a dispatch
            e0.record(); launch(fn, iters); e1.record(); torch.cuda.synchronize()
            event_ms = e0.elapsed_time(e1)
            wall_ms = float(stamps.view(BLOCKS, 2)[:, 1].max().item()) / 1e5
        points.append(kb.value({"op": what, "check": "100 MHz s_memrealtime"}, [wall_ms / event_ms],
                               what="slowest block's s_memrealtime ms over event-pair ms of the dispatch", unit="x",
                               claimed=1.0, line=102))
        kern, smi, idle_smi = [], [], []
        for _ in range(REPS):
            with kb.card(), kb.quiet():
                torch.cuda.synchronize(); time.sleep(3.0)
                idle_smi.append(smi_sclk())
                t0 = time.time()
                while time.time() - t0 < 0.2:
                    launch(fn, iters); torch.cuda.synchronize()
                kern.append(in_kernel_mhz())
                time.sleep(0.1)
                smi.append(smi_sclk())
        place = {"op": what, "dispatch_ms": 10, "batch_ms": 200}
        points.append(kb.value({**place, "clock": "in-kernel s_memtime/s_memrealtime, last dispatch"}, kern,
                               what="sclk MHz", unit="MHz", line=102))
        points.append(kb.value({**place, "clock": "rocm-smi --showclocks 0.1 s after the batch"}, smi,
                               what="sclk MHz", unit="MHz", line=102))
        points.append(kb.value({**place, "clock": "rocm-smi over in-kernel"}, [a / b for a, b in zip(smi, kern)],
                               what="rocm-smi sclk 0.1 s after the batch over in-kernel sclk", unit="x", line=102,
                               original=name == "clk"))
        points.append(kb.value({"op": "rocm-smi --showclocks", "state": "after 3 s idle, pad stopped", "probe": what},
                               idle_smi, what="sclk MHz", unit="MHz", line=102))
        if name == "clk":
            short = max(1, iters // 10)
            t = kb.time_arms(task, {"VALU loop ~1 ms": lambda: launch(fn, short),
                                    "VALU loop ~1 ms (again)": lambda: launch(fn, short)}, rounds=8)
            points.append(kb.point({"op": what, "dispatch_ms": 1}, t["VALU loop ~1 ms"],
                                   t["VALU loop ~1 ms (again)"], labels=("VALU loop ~1 ms", "VALU loop ~1 ms (again)"),
                                   control=True, line=102))
    return {"points": points, "finding": "see verdict lines"}
