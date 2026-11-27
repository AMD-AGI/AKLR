"""gemm/schedule_and_locality.md line 182 (E42):
"Gate any mask change on the ISA's `vgpr_spill_count` before benchmarking. Hint counts must come from the loop in
front of you. A copied table can be worse than none: (E42) on a FlyDSL fp8 GEMM, tables computed for a smaller tile
ran up to 19% slower than no hints, tables for a larger tile 9-13% faster than no hints and within 6% of the tile's
own."

Kernel: aiter's FlyDSL preshuffle fp8 GEMM (aiter/ops/flydsl/kernels/preshuffle_gemm.py, the descendant of E42's
FlyDSL kernels/gemm/preshuffle_gemm.py), copied to variants/preshuffle with one new argument sched_tile: the gfx950
hot-loop sched_group_barrier table is computed from another tile's counts (MFMAs per K tile, A LDS reads, global
loads, LDS writes, preloads); nothing else changes. "no hints" is the kernel's own enable_scheduler=False.
Per-token x scale and per-channel w scale, bf16 out, B preshuffled (16, 16), 2 LDS stages, no split-K.
Timed with kb.time_arms on the check's own tensors (AKLR's graph ruler, cache flushed before each call); accuracy
against a float64 reference, gate SNR >= 30 dB.
Axes: tile (128x128x128 and 64x256x128, each with the table of the next smaller and the next larger tile_m),
N = K (8192 as in E42, and 2048), M (tiles against 256 CUs: M 512 at N 8192 is 256 128x128 tiles, M 4096 is 2048).
"""
import importlib.util
import math
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kbcheck as kb
import common as c

META = {"order": "gemm__schedule_and_locality__03_3_scheduling_hints_and_fences",
        "page": "gemm/schedule_and_locality.md", "statements": [182]}
TILES = {(128, 128, 128): ((64, 128, 128), (256, 128, 128)),
         (64, 256, 128): ((32, 256, 128), (128, 256, 128))}
SHAPES = [(512, 8192, 8192), (4096, 8192, 8192), (512, 2048, 2048)]


def _module():
    spec = importlib.util.spec_from_file_location("kb_preshuffle_gemm_sched_tile",
                                                  HERE / "variants" / "preshuffle" / "preshuffle_gemm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run():
    import torch
    from aiter.ops.flydsl.gemm_kernels import _run_compiled
    from aiter.ops.shuffle import shuffle_weight
    import flydsl.expr as fx

    pg = _module()
    points, notes = [], []
    clock_task = c.task(c.IMPLS + "gemm_n2304_k1536/595f5d5c86d5c218.json", 2304, 1536, [512])
    fp8 = torch.float8_e4m3fn
    for m, n, k in SHAPES:
        torch.manual_seed(0)
        x = torch.randn(m, k, device="cuda")
        w = torch.randn(n, k, device="cuda")
        xs = (x.abs().amax(1, keepdim=True) / 240).float()
        ws = (w.abs().amax(1, keepdim=True) / 240).float()
        xq, wq = (x / xs).to(fp8), (w / ws).to(fp8)
        ref = ((xq.double() @ wq.double().T) * xs.double() * ws.double().T)
        wsh = shuffle_weight(wq, layout=(16, 16))
        out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
        sem = torch.empty(0, dtype=torch.int32, device="cuda")
        bias = torch.empty(0, dtype=torch.bfloat16, device="cuda")
        args = (out.view(-1), out.view(-1), sem, xq.view(torch.int8).view(-1), wsh.view(torch.int8).view(-1),
                xs.view(-1), ws.view(-1), bias, m, n)

        def arm(tile, sched_tile, enable=True):
            exe = pg.compile_preshuffle_gemm(N=n, K=k, tile_m=tile[0], tile_n=tile[1], tile_k=tile[2],
                                             in_dtype="fp8", out_dtype="bf16", enable_scheduler=enable,
                                             sched_tile=sched_tile)
            return lambda: _run_compiled(exe, *args, fx.Stream(torch.cuda.current_stream()))

        for tile, (smaller, larger) in TILES.items():
            arms = {"none": arm(tile, None, False), "own": arm(tile, None), "smaller": arm(tile, smaller),
                    "larger": arm(tile, larger)}
            good = {}
            for label, fn in arms.items():
                out.zero_()
                fn()
                torch.cuda.synchronize()
                d = out.double() - ref
                snr = 10 * math.log10(float((ref * ref).sum()) / max(float((d * d).sum()), 1e-300))
                notes.append(f"m={m} n={n} k={k} tile={tile} {label}: snr {snr:.1f} dB")
                if snr >= 30:
                    good[label] = fn
            control = (m, n) == (512, 8192) and tile == (128, 128, 128)
            if control and "own" in good:
                good["own again"] = good["own"]
            r = kb.time_arms(clock_task, good)
            place = {"op": "gemm_a8w8_preshuffle", "m": m, "n": n, "k": k, "tile": "x".join(map(str, tile))}
            name = {"none": "no hints (enable_scheduler off)", "own": "hint table of its own tile",
                    "smaller": "hint table of tile " + "x".join(map(str, smaller)),
                    "larger": "hint table of tile " + "x".join(map(str, larger))}
            for a, b, claim in (("none", "smaller", "a"), ("larger", "none", "a"), ("own", "larger", "tie"),
                                ("own", "none", None)):
                if a in r and b in r:
                    points.append(kb.point(place, r[a], r[b], labels=(name[a], name[b]), claim=claim,
                                           original=n == 8192, line=182))
            if "own again" in r:
                points.append(kb.point(place, r["own"], r["own again"], labels=(name["own"], name["own"] + ", again"),
                                       control=True, line=182))
    for line in notes:
        print(line)
    return {"points": points, "notes": notes, "finding": "see points"}
