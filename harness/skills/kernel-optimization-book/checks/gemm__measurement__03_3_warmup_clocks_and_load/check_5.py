"""gemm/measurement.md section 3 "Warmup, clocks and load", line 109, the mechanism.

line 109 (E12): "Measure CU-fill levers under the real load mix. An isolated loop let the under-filled arm boost to
  1699 MHz and made a tail split look negative; under the real mix both arms ran at ~1605 MHz and the split won by
  21.5% on the scored table."

E12's MXFP4 wgrad GEMM is not here. check_2 compares a split-K against hipBLASLt on kbcheck's ruler isolated and
after an 8192^3 GEMM; this check measures the clock claim itself, with clk/clk_mfma probes (clk/clk.hip: every
block stamps s_memtime and s_memrealtime, in-kernel sclk = median dclock / dwall * 100 MHz) inside a kbcheck quiet
block (pad and worker stopped):
  * isolated loop: the probe alone, back to back for 1 s, under-filled (32 blocks of 256 threads, 1 wave per SIMD
    on 32 of 256 CUs) and full-card (1024 blocks);
  * mix: the under-filled probe after every bf16 8192^3 hipBLASLt GEMM (a full-card, power-capped neighbour), 1 s.
The probe's in-kernel clock in the last 0.5 s, and its event-pair time per dispatch (a = isolated, b = in the mix,
paired by rep), are compared.
"""
import ctypes, re, statistics, subprocess, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__measurement__03_3_warmup_clocks_and_load", "page": "gemm/measurement.md",
        "statements": [109]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1280_k7168/67a621bfd7700a60.json"
REPS = 4
FULL, SMALL = 1024, 32


def build():
    hip = ctypes.CDLL([l.split()[-1] for l in open("/proc/self/maps") if "libamdhip64" in l][0])
    out = str(Path(tempfile.mkdtemp(prefix="kbclk_")) / "clk.co")
    subprocess.run(["hipcc", "--genco", "--offload-arch=gfx950", "-O3", str(HERE / "clk" / "clk.hip"), "-o", out],
                   check=True, capture_output=True)
    mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
    assert hip.hipModuleLoad(ctypes.byref(mod), out.encode()) == 0
    assert hip.hipModuleGetFunction(ctypes.byref(fn), mod, b"clk_mfma") == 0
    return hip, fn


def run():
    import torch
    points = []
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": 64}]))
    hip, fn = build()
    out = torch.empty(FULL, device="cuda", dtype=torch.float32)
    stamps = torch.zeros(2 * FULL, device="cuda", dtype=torch.int64)
    ha = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    hb = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)

    def launch(blocks, iters):
        it = ctypes.c_int(iters)
        args = [ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(stamps.data_ptr()), it]
        arr = (ctypes.c_void_p * 3)(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args])
        st = torch.cuda.current_stream().cuda_stream
        assert hip.hipModuleLaunchKernel(fn, blocks, 1, 1, 256, 1, 1, 0, ctypes.c_void_p(st), arr, None) == 0

    def mhz(blocks):
        st = stamps.view(FULL, 2)[:blocks].double().cpu()
        return float(statistics.median((st[:, 0] / st[:, 1] * 100.0).tolist()))

    def loop(blocks, iters, heavy, seconds=1.0):
        """Back to back for `seconds`; returns (median in-kernel MHz, median event ms of the probe) of the last half."""
        clocks, times = [], []
        t0 = time.time()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        while time.time() - t0 < seconds:
            if heavy:
                torch.matmul(ha, hb)
            e0.record(); launch(blocks, iters); e1.record()
            e1.synchronize()
            if time.time() - t0 > seconds / 2:
                clocks.append(mhz(blocks)); times.append(1000.0 * e0.elapsed_time(e1))
        return statistics.median(clocks), statistics.median(times)

    with kb.card(), kb.quiet():
        launch(SMALL, 1000); torch.matmul(ha, hb); torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); launch(SMALL, 20000); e1.record(); torch.cuda.synchronize()
        iters = int(20000 * 0.5 / e0.elapsed_time(e1))  # ~0.5 ms a dispatch (a heavy GEMM is ~0.7 ms)
    res = {k: ([], []) for k in ("small isolated", "small in mix", "full isolated", "small isolated (again)")}
    for _ in range(REPS):
        with kb.card(), kb.quiet():
            for key, blocks, heavy in (("small isolated", SMALL, False), ("small in mix", SMALL, True),
                                       ("full isolated", FULL, False), ("small isolated (again)", SMALL, False)):
                c, t = loop(blocks, iters, heavy)
                res[key][0].append(c); res[key][1].append(t)
    base = {"op": "MFMA probe", "probe_ms": 0.5}
    for key, blocks in (("small isolated", SMALL), ("small in mix", SMALL), ("full isolated", FULL)):
        points.append(kb.value({**base, "blocks": blocks, "where": key}, res[key][0], what="in-kernel sclk MHz",
                               unit="MHz", line=109))
    points.append(kb.point({**base, "blocks": SMALL, "neighbour": "bf16 8192^3 GEMM before every dispatch"},
                           res["small isolated"][1], res["small in mix"][1],
                           labels=("under-filled probe, isolated loop", "under-filled probe, in the mix"),
                           claim="a", line=109))
    points.append(kb.point({**base, "blocks": SMALL, "clock": "in-kernel MHz as readings"},
                           [1e6 / c for c in res["small isolated"][0]], [1e6 / c for c in res["small in mix"][0]],
                           labels=("isolated loop clock period", "in-mix clock period"), claim="a", line=109))
    points.append(kb.point({**base, "blocks": SMALL, "where": "isolated"}, res["small isolated"][1],
                           res["small isolated (again)"][1], labels=("isolated loop", "isolated loop (again)"),
                           control=True, line=109))
    return {"points": points, "finding": "see verdict lines"}
