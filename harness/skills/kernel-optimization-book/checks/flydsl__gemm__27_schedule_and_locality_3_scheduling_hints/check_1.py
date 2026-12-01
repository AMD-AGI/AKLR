"""flydsl/gemm.md line 334 (unmarked, no evidence):
"FlyDSL's `hot_loop_scheduler` is the reference use. `preshuffle_gemm` builds one hint table per tile. On gfx950 it
spreads the LDS reads evenly over all MFMAs; the VMEM loads left after the preload are spread evenly only when there
are at least as many as MFMAs, and otherwise go one after each of the first MFMAs (PS:454-460). Both hold for sync
and async copy; the sync path also places its LDS writes at the tail. `preload=(dsrd, dvmem)` sets how many go ahead
of the first MFMA (PS:439-494)."

A description of code. FlyDSL v0.3.2's own kernels/gemm/preshuffle_gemm.py is not on this machine; aiter's FlyDSL
copy (aiter/ops/flydsl/kernels/preshuffle_gemm.py, the kernel aiter's a8w8 preshuffle GEMM runs) is. This check
reads the hint table that copy really emits: its module-level `rocdl` is replaced by a recorder that logs every
sched_* call and forwards it, a configuration is compiled (FlyDSL cache off, so the trace runs) and launched once, and
the logged hot-loop table (the calls between two sched_barrier(0) that contain sched_mfma) is compared with each
clause of the statement. One kb.value per clause and configuration: 1 if the table does what the page says, else 0.

Configurations (gfx950), chosen to sit on both sides of each branch of the code:
  fp8 128x128x128 sync, preload (0,0) (no table entry); fp8 256x128x128 sync, preload (6,6) (table entry);
  fp8 256x128x128 async copy; fp8 16x128x256 sync, preload (2,2), VMEM loads >= MFMAs;
  bf16 128x128x64 sync (preload forced (0,0) for 16-bit), VMEM loads < MFMAs.
Plus timing at M=N=K=4096 (fp8 tile 256x128x128, bf16 tile 128x128x64): table on vs enable_scheduler=False;
a control at the fp8 place. Accuracy gate: SNR >= 30 dB against a float64 reference of the same quantized inputs.
"""
import importlib.util
import math
import os
import sys

os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__gemm__27_schedule_and_locality_3_scheduling_hints",
        "page": "flydsl/gemm.md", "statements": [334]}
PS_FILE = "/opt/venv/lib/python3.12/site-packages/aiter/ops/flydsl/kernels/preshuffle_gemm.py"
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n2304_k1536/595f5d5c86d5c218.json"
CONFIGS = [  # name, in_dtype, (tile_m, tile_n, tile_k), async, (M, N, K)
    ("fp8 128x128x128 sync", "fp8", (128, 128, 128), False, (256, 1024, 1024)),
    ("fp8 256x128x128 sync", "fp8", (256, 128, 128), False, (512, 1024, 1024)),
    ("fp8 256x128x128 async", "fp8", (256, 128, 128), True, (512, 1024, 1024)),
    ("fp8 16x128x256 sync", "fp8", (16, 128, 256), False, (64, 1024, 1024)),
    ("bf16 128x128x64 sync", "bf16", (128, 128, 64), False, (256, 1024, 1024)),
]


class Recorder:
    def __init__(self, real):
        self._real, self.log = real, []

    def __getattr__(self, name):
        attr = getattr(self._real, name)
        if name.startswith("sched_"):
            def wrapped(*a, **k):
                self.log.append((name[6:], int(a[0]) if a else None))
                return attr(*a, **k)
            return wrapped
        return attr


def module():
    import aiter.ops.flydsl.kernels  # noqa: F401  (parent package of the relative imports)
    spec = importlib.util.spec_from_file_location("aiter.ops.flydsl.kernels.kb_ps_rec", PS_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.rocdl = Recorder(mod.rocdl)
    return mod


def hot_table(log):
    """The first run of calls ending at sched_barrier(0) that contains MFMA groups."""
    cur = []
    for op, n in log:
        if op == "barrier":
            if any(o == "mfma" for o, _ in cur):
                return cur
            cur = []
        else:
            cur.append((op, n))
    return cur


def expected_counts(dtype, tile, is_async):
    """The loop's instruction counts as the kernel computes them (same formulas as the source), gfx950, 4 waves."""
    tm, tn, tk = tile
    eb = 1 if dtype == "fp8" else 2
    threads = 256
    a_loads = tm * tk * eb // threads // 16
    b_loads = tn * tk * eb // threads // 16
    ds = tm * tk * eb // 64 // 16
    k_per_mfma = 128 if (dtype == "fp8" and tk % 128 == 0) else 32
    mfma = (tk // k_per_mfma) * (tm // 16) * (tn // 4 // 16)
    return dict(a_loads=a_loads, gmem=a_loads + b_loads, ds=ds, mfma=mfma)


def analyse(table, cnt, preload, is_async):
    """Per clause: does the table do what line 334 says?"""
    # positions: slot i = the hints after the i-th sched_mfma(1); head = before the first MFMA
    head, slots = [], []
    for op, n in table:
        if op == "mfma":
            slots.append([])
        elif slots:
            slots[-1].append((op, n))
        else:
            head.append((op, n))
    per = lambda kind: [sum(n for o, n in s if o == kind) for s in slots]
    dsrd, vmem, dswr = per("dsrd"), per("vmem"), per("dswr")
    head_v = sum(n for o, n in head if o == "vmem")
    head_d = sum(n for o, n in head if o == "dsrd")
    pd, pv = min(preload[0], cnt["ds"]), min(preload[1], cnt["gmem"])
    res = {"mfma groups": len(slots), "head vmem": head_v, "head dsrd": head_d,
           "dsrd per mfma": dsrd, "vmem per mfma": vmem, "dswr per mfma": dswr}
    ok = {}
    ok["one sched_mfma(1) per MFMA"] = len(slots) == cnt["mfma"] and all(n == 1 for o, n in table if o == "mfma")
    ok["preload ahead of first MFMA"] = head_v == pv and head_d == pd
    rem_d, rem_v = cnt["ds"] - pd, cnt["gmem"] - pv
    ok["LDS reads spread evenly"] = sum(dsrd) == rem_d and (max(dsrd) - min(dsrd) <= 1 if dsrd else True)
    if 0 < rem_v < cnt["mfma"]:
        ok["VMEM one after each of the first MFMAs"] = vmem == [1] * rem_v + [0] * (cnt["mfma"] - rem_v)
    else:
        ok["VMEM spread evenly"] = sum(vmem) == rem_v and max(vmem) - min(vmem) <= 1
    if is_async:
        ok["no LDS writes (async)"] = sum(dswr) == 0
    else:
        nz = [i for i, x in enumerate(dswr) if x]
        last_rd = max([i for i, x in enumerate(dsrd) if x], default=-1)
        ok["LDS writes at the tail, after the last LDS read"] = (
            sum(dswr) == cnt["a_loads"] and bool(nz) and nz[-1] == len(dswr) - 1
            and nz == list(range(nz[0], len(dswr))) and nz[0] > last_rd)
    return res, ok


def run():
    import torch
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
    from aiter.ops.shuffle import shuffle_weight

    ps = module()
    points, notes = [], []

    def make(dtype, tile, is_async, shape, enable=True):
        m, n, k = shape
        torch.manual_seed(0)
        x = torch.randn(m, k, device="cuda")
        w = torch.randn(n, k, device="cuda")
        if dtype == "fp8":
            f8 = torch.float8_e4m3fn
            xs = (x.abs().amax(1, keepdim=True) / 240).float()
            ws = (w.abs().amax(1, keepdim=True) / 240).float()
            xq, wq = (x / xs).to(f8), (w / ws).to(f8)
            ref = (xq.double() @ wq.double().T) * xs.double() * ws.double().T
            a_arg, b_arg = xq.view(torch.int8).view(-1), shuffle_weight(wq, layout=(16, 16)).view(torch.int8).view(-1)
        else:
            xq, wq = x.bfloat16(), w.bfloat16()
            xs, ws = torch.ones(m, device="cuda"), torch.ones(n, device="cuda")
            ref = xq.double() @ wq.double().T
            a_arg, b_arg = xq.view(-1), shuffle_weight(wq, layout=(16, 16)).view(-1)
        out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
        sem = torch.empty(0, dtype=torch.int32, device="cuda")
        bias = torch.empty(0, dtype=torch.bfloat16, device="cuda")
        exe = ps.compile_preshuffle_gemm(N=n, K=k, tile_m=tile[0], tile_n=tile[1], tile_k=tile[2], in_dtype=dtype,
                                         out_dtype="bf16", use_async_copy=is_async, enable_scheduler=enable)
        args = (out.view(-1), out.view(-1), sem, a_arg, b_arg, xs.view(-1), ws.view(-1), bias, m, n)
        fn = lambda: _run_compiled(exe, *args, fx.Stream(torch.cuda.current_stream()))
        ps.rocdl.log.clear()
        out.zero_()
        fn()
        torch.cuda.synchronize()
        d = out.double() - ref
        snr = 10 * math.log10(float((ref * ref).sum()) / max(float((d * d).sum()), 1e-300))
        return fn, list(ps.rocdl.log), snr

    for name, dtype, tile, is_async, shape in CONFIGS:
        _, log, snr = make(dtype, tile, is_async, shape)
        cnt = expected_counts(dtype, tile, is_async)
        preload = ps._get_preload(*tile) if dtype == "fp8" else (0, 0)
        res, ok = analyse(hot_table(log), cnt, preload, is_async)
        notes.append(f"{name}: snr {snr:.1f} dB, counts {cnt}, preload {preload}, table {res}, clauses {ok}")
        place = {"op": "gemm_preshuffle_hint_table", "dtype": dtype, "tile": "x".join(map(str, tile)),
                 "copy": "async" if is_async else "sync", "preload": f"{preload[0]},{preload[1]}"}
        for clause, good in ok.items():
            points.append(kb.value({**place, "clause": clause}, [1.0 if good else 0.0], what="clause holds (1/0)",
                                   claimed=1.0, unit=None, line=334, original=True))

    # timing: does the table matter at all (hints on vs enable_scheduler=False), plus the control at the first place
    clock = kb.Task(kb.schema_text(CLOCK, axes={"n": 2304, "k": 1536}, workloads=[{"m": 512}]))
    for dtype, tile, preload in (("fp8", (256, 128, 128), "6,6"), ("bf16", (128, 128, 64), "0,0")):
        shape = (4096, 4096, 4096)
        on, _, s_on = make(dtype, tile, False, shape, True)
        off, _, s_off = make(dtype, tile, False, shape, False)
        notes.append(f"timing {dtype} 4096^3 tile {tile}: snr on {s_on:.1f} off {s_off:.1f}")
        if min(s_on, s_off) < 30:
            continue
        arms = {"on": on, "off": off}
        if dtype == "fp8":
            arms["on again"] = on
        r = kb.time_arms(clock, arms)
        place = {"op": "gemm_preshuffle", "dtype": dtype, "m": 4096, "n": 4096, "k": 4096,
                 "tile": "x".join(map(str, tile)), "copy": "sync", "preload": preload}
        points.append(kb.point(place, r["on"], r["off"],
                               labels=("hot_loop_scheduler table", "no hints (enable_scheduler=False)"), line=334))
        if "on again" in r:
            points.append(kb.point(place, r["on"], r["on again"], labels=("hot_loop_scheduler table", "same, again"),
                                   control=True, line=334))
    for line in notes:
        print(line)
    bad = [p["place"] for p in points if p.get("kind") == "value" and p["median"] != 1.0]
    return {"points": points, "notes": notes,
            "finding": "every clause holds in every configuration" if not bad else f"clauses failing: {bad}"}
