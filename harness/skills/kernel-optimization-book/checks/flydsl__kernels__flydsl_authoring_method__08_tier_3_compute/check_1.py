"""flydsl/kernels/flydsl_authoring_method.md, section "Tier 3 — compute", line 171 (E6):
"Scheduler tuning — match `sched_mfma` group counts to the actual MFMA ops per iteration; verify
`sched_dswr`/`sched_dsrd` timing. Copied constants are not reliably worse or better than none: time any schedule,
copied or your own, against no hints before keeping it. (field, E6) On FlyDSL's fp8 preshuffle GEMM a copied schedule
ran 4-8% slower on two tiles and took 10% less time on a third; one tile's own schedule was 7% slower."
E6: kernels/gemm/preshuffle_gemm.py, fp8, M=N=16384, K=4096, time against no hints: another tile's sched_* sequence
0.90x, 1.08x, 1.04x on three tiles; each tile's own schedule 0.97x, 0.98x, 1.07x.

Kernel: aiter's FlyDSL preshuffle fp8 GEMM (aiter/ops/flydsl/kernels/preshuffle_gemm.py, descendant of FlyDSL's
kernels/gemm/preshuffle_gemm.py), copied to variants/preshuffle with one new argument sched_tile: the gfx950 hot-loop
sched_group_barrier table (sched_mfma/sched_dsrd/sched_vmem/sched_dswr counts) is computed from another tile's
counts; nothing else changes. "no hints" is the kernel's own enable_scheduler=False.
Per-token x scale, per-channel w scale, bf16 out, B preshuffled (16, 16), 2 LDS stages, no split-K.
Timed with kb.time_arms on the check's own tensors (AKLR graph ruler, cache flushed before each call); accuracy
against a float64 reference of the same fp8 inputs, gate SNR >= 30 dB.
Axes: tile (3 tiles at E6's shape), M x N (tile count vs 256 CUs: 16384x16384 with 128x128 is 16384 tiles,
512x8192 is 256 tiles, 512x2048 is 64 tiles = under one wave), K (4096, 8192, 2048).
"""
import importlib.util
import math
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
HERE = Path(__file__).resolve().parent
import kbcheck as kb

META = {"order": "flydsl__kernels__flydsl_authoring_method__08_tier_3_compute",
        "page": "flydsl/kernels/flydsl_authoring_method.md", "statements": [171]}
# tile -> (smaller tile, larger tile) whose schedule is copied
TILES = {(128, 128, 128): ((64, 128, 128), (256, 128, 128)),
         (64, 256, 128): ((32, 256, 128), (128, 256, 128)),
         (128, 256, 128): ((64, 256, 128), (256, 256, 128))}
ORIGINAL = (16384, 16384, 4096)
SHAPES = {ORIGINAL: list(TILES), (512, 8192, 8192): list(TILES)[:2], (512, 2048, 2048): list(TILES)[:2]}
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n2304_k1536/595f5d5c86d5c218.json"


def _module():
    spec = importlib.util.spec_from_file_location("kb_tier3_preshuffle_sched_tile",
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
    clock_task = kb.Task(kb.schema_text(CLOCK, axes={"n": 2304, "k": 1536}, workloads=[{"m": 512}]))
    fp8 = torch.float8_e4m3fn
    ts = lambda t: "x".join(map(str, t))
    for (m, n, k), tiles in SHAPES.items():
        torch.manual_seed(0)
        x = torch.randn(m, k, device="cuda")
        w = torch.randn(n, k, device="cuda")
        xs = (x.abs().amax(1, keepdim=True) / 240).float()
        ws = (w.abs().amax(1, keepdim=True) / 240).float()
        xq, wq = (x / xs).to(fp8), (w / ws).to(fp8)
        del x, w
        ref = ((xq.double() @ wq.double().T) * xs.double() * ws.double().T)
        ref_e = float((ref * ref).sum())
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

        for tile in tiles:
            smaller, larger = TILES[tile]
            arms, good = {}, {}
            for label, st, en in (("none", None, False), ("own", None, True), ("smaller", smaller, True),
                                  ("larger", larger, True)):
                try:
                    arms[label] = arm(tile, st, en)
                    out.zero_()
                    arms[label]()
                    torch.cuda.synchronize()
                except Exception as e:
                    notes.append(f"m={m} n={n} k={k} tile={ts(tile)} {label}: failed {type(e).__name__}: {str(e)[:200]}")
                    continue
                d = out.double() - ref
                snr = 10 * math.log10(ref_e / max(float((d * d).sum()), 1e-300))
                del d
                notes.append(f"m={m} n={n} k={k} tile={ts(tile)} {label}: snr {snr:.1f} dB")
                if snr >= 30:
                    good[label] = arms[label]
            control = (m, n, k) == ORIGINAL and tile == (128, 128, 128)
            if control and "own" in good:
                good["own again"] = good["own"]
            r = kb.time_arms(clock_task, good)
            place = {"op": "gemm_a8w8_preshuffle", "m": m, "n": n, "k": k, "tile": ts(tile)}
            name = {"none": "no sched hints (enable_scheduler off)", "own": "sched hints of its own tile",
                    "smaller": "sched hints copied from tile " + ts(smaller),
                    "larger": "sched hints copied from tile " + ts(larger)}
            for a in ("own", "smaller", "larger"):
                if a in r and "none" in r:
                    points.append(kb.point(place, r[a], r["none"], labels=(name[a], name["none"]), claim=None,
                                           original=(m, n, k) == ORIGINAL, line=171))
            if "own again" in r:
                points.append(kb.point(place, r["own"], r["own again"], labels=(name["own"], name["own"] + ", again"),
                                       control=True, line=171))
        del ref, out, xq, wq, wsh
        torch.cuda.empty_cache()
    for line in notes:
        print(line)
    return {"points": points, "notes": notes,
            "finding": "per tile and shape: time of own / copied sched_* tables over no hints on FlyDSL fp8 preshuffle"}
