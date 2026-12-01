"""Same as check_1, with a second 4-wave arm: block_k 32 and a 4-deep LDS ring (128 KiB) instead of block_k 64, 2
stages, so the 4-wave design is not judged by one pipeline depth.

gemm/mainloop.md §1 "Two large-tile loop designs — race them, do not pick by rule".

line 82:  "Where it wins | short K, where the epilogue is a large share of the time and the second wave per SIMD overlaps
           it [8-wave] | long K, where the steady state amortizes an epilogue that nothing overlaps [4-wave]"
line 90:  "Why the 4-wave tile wins on long K ... The 4-wave lead grew with K, from 6.4% at K=8192 to 10.5% at K=28672"
           (E2, E3: Turbo MXFP4, M=N=8192; Turbo's kernels are not on this machine)
line 100: "Why it loses on short K ... only offers the whole loop when ceil(K/128) >= 16 ... race them"

Turbo's MXFP4 kernels are not here, so the relation is measured on bf16 with one builder that offers both designs
(p3B's FlyDSL GEMM builder, aiter's a16w16 gfx950 kernels, generalized to any m, n, k in arms/base.py):
  8-wave: 256x256x64 tile, 512 threads, waves 2x4, two half-tile wave groups in ping-pong (2 waves per SIMD)
  4-wave: 256x256x64 tile, 256 threads, waves 2x2 (128x128 per wave, 1 wave per SIMD), full-tile 2-stage LDS
          pipeline, K loop unrolled at compile time (the "compiled K loop" variant of line 85, not Turbo's asm loop)
Axes: K steps per tile (the book's boundary ceil(K/128) = 16, K = 2048), tiles against 256 CUs (m = n = 2048: 64
tiles; 4096: 256 tiles, one wave; 8192: 1024 tiles).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__mainloop__02_1_two_large_tile_loop_designs_race_them_", "page": "gemm/mainloop.md",
        "statements": [82, 90, 100]}

GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
HERE = Path(__file__).resolve().parent
L8 = "8-wave 2x4, 2 waves/SIMD, half-tile ping-pong, 256x256"
L4 = "4-wave 2x2, 1 wave/SIMD, full-tile compiled K loop, 256x256x32 4-stage LDS ring"

# (m = n, k)
PLACES = [(4096, 1024), (4096, 4096), (4096, 16384), (8192, 8192)]
SNR_DB = 60.0   # bf16 GEMM with fp32 accumulation: both arms read ~90 dB or exact against the baseline


def run():
    w8 = kb.load_dir(HERE / "arms" / "w8")
    w4 = kb.load_dir(HERE / "arms" / "w4k32")
    points, notes = [], []
    for mn, k in PLACES:
        task = kb.Task(kb.schema_text(GEMM, axes={"n": mn, "k": k}, workloads=[{"m": mn}]))
        case = task.cases[0]
        for label, kern in (("w8", w8), ("w4", w4)):
            acc = kb.accuracy(task, kern.run, case)["out"]
            assert acc["snr_db"] >= SNR_DB and acc["nonfinite_match"], (mn, k, label, acc)
        arms = {L8: w8.run, L4: w4.run}
        if (mn, k) == (4096, 4096):
            arms[L4 + " (copy)"] = w4.run
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "m": mn, "n": mn, "k": k, "tiles_256x256": (mn // 256) ** 2,
                 "k_iters_128": -(-k // 128), "dtype": "bf16"}
        # the book: 4-wave wins at long K (ceil(K/128) >= 16), 8-wave at short K
        claim = "a" if k >= 2048 else "b"
        for line in (82, 100):
            points.append(kb.point(place, t[L4], t[L8], labels=(L4, L8), claim=claim, original=False, line=line))
        if k >= 8192:
            points.append(kb.point(place, t[L4], t[L8], labels=(L4, L8), claim="a", original=False, line=90))
        if (mn, k) == (4096, 4096):
            points.append(kb.point(place, t[L4], t[L4 + " (copy)"], labels=(L4, L4 + " (copy)"),
                                   control=True, line=82))
    return {"points": points,
            "finding": "4-wave 2x2 (1 wave/SIMD) against 8-wave 2x4 (2 waves/SIMD) 256x256 bf16 tiles across K and tile count"}
