"""gemm/small_m.md section 5, lines 279 and 281, on aiter's FlyDSL split-K HGEMM (the kernel of E142, E66, E67).

line 279: "For a row-major (N, K) B, `block_k` is the DRAM burst length of each row segment. (E142) At M=8 with 2
stages and B cold, the better of 64 and 128 took 17-46% longer than 256 at K 7168-16384; 512 was 2-7% faster still
where its grid fit at one workgroup per CU and 19-34% slower where it did not; with stages raced, 128 x 4 tied or beat
256 on 2 of 4 shapes. (E62, E63, E64) ... at K=2048 128 x 6 stages beat 256 x 4. (E65) ... race `block_k` together
with the stage count it leaves room for."

line 281: "Stages of a ring the waves share: a third stage usually paid, further ones rarely; time jumps where LDS
per workgroup leaves the grid no longer co-resident ... (E66, E67) 2 -> 4 stages was 1.43x at the winning tile. At a
fixed tile, time jumped where LDS per workgroup crossed 81920 B (2 -> 1 workgroup per CU). (E142) Over 8 tiles at M=8,
2 -> 3 stages paid 4-25% on 5 and lost on 2; later stages moved the time by under 1.3% until a step left fewer
workgroups resident than the grid, which added 3-25%."

Arms: aiter's gemm_a16w16_gfx950 'ft' kernel (flydsl_hgemm), B (N, K) row-major through an LDS ring all waves share,
split-K by atomics in the launch; one knob changed per pair. The ruler flushes the cache before every call (B cold).
LDS per workgroup = stages * (block_m + block_n) * block_k * 2 B; 160 KiB per CU.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/exp")
import kbcheck as kb
import common as c

META = {"order": "gemm__small_m__05_5_tile_warps_and_pipeline", "page": "gemm/small_m.md", "statements": [279, 281]}


def lds(bm, bn, bk, st):
    return st * (bm + bn) * bk * 2


def per_cu(bm, bn, bk, st):
    return min(163840 // lds(bm, bn, bk, st), 8)


def run():
    points, notes = [], []

    def place(n, k, m, bm, bn, ks, **extra):
        return {"op": "gemm", "n": n, "k": k, "m": m, "tile": f"{bm}x{bn}", "split_k": ks,
                "grid": -(-m // bm) * (n // bn) * ks, **extra}

    # ---- line 279: block_k at 2 stages, and with stages raced -------------------------------------------------
    # (n, k, m, block_m, block_n, split_k, waves along N, original?)
    shapes = [
        (2048, 16384, 8, 16, 64, 4, 2, True),    # grid 128: one WG a CU at 512
        (4096, 7168, 8, 16, 64, 4, 2, True),     # grid 256
        (6144, 16384, 8, 16, 32, 4, 2, True),    # grid 768: 512 leaves it two rounds
        (16384, 2048, 8, 16, 64, 1, 2, False),   # K=2048, below the K range measured; grid 256
        (4096, 7168, 64, 16, 64, 4, 2, False),   # m=64: 4 M tiles, grid 1024
    ]
    for n, k, m, bm, bn, ks, nw, orig in shapes:
        cfgs = {bk: (bm, bn, bk, 2, ks, 1, nw, 1) for bk in ((64, 128, 256, 512) if orig else (128, 256, 512))}
        runs = {f"block_k {bk} x 2 stages": c.hgemm(*cfg) for bk, cfg in cfgs.items()}
        extra = {}
        if (n, k, m) in ((2048, 16384, 8), (4096, 7168, 8)):
            extra = {"block_k 128 x 4 stages": c.hgemm(bm, bn, 128, 4, ks, 1, nw, 1),
                     "block_k 256 x 3 stages": c.hgemm(bm, bn, 256, 3, ks, 1, nw, 1)}
        if (n, k, m) == (16384, 2048, 8):
            extra = {"block_k 128 x 6 stages": c.hgemm(bm, bn, 128, 6, ks, 1, nw, 1),
                     "block_k 256 x 4 stages": c.hgemm(bm, bn, 256, 4, ks, 1, nw, 1)}
        if (n, k, m) == (2048, 16384, 8):
            extra["block_k 256 x 2 stages (again)"] = runs["block_k 256 x 2 stages"]
        times, snr = c.race(n, k, m, {**runs, **extra})
        p = place(n, k, m, bm, bn, ks)
        a = "block_k 256 x 2 stages"
        points.append(kb.point(p, times[a], times["block_k 128 x 2 stages"], labels=(a, "block_k 128 x 2 stages"),
                               claim="a" if orig else None, original=orig, line=279))
        if "block_k 64 x 2 stages" in times:
            points.append(kb.point(p, times[a], times["block_k 64 x 2 stages"], labels=(a, "block_k 64 x 2 stages"),
                                   claim="a", original=True, line=279))
        fits = p["grid"] <= 256 * per_cu(bm, bn, 512, 2)
        points.append(kb.point({**p, "block_k 512 grid co-resident": fits}, times[a], times["block_k 512 x 2 stages"],
                               labels=(a, "block_k 512 x 2 stages"), claim=("b" if fits else "a") if orig else None,
                               original=orig, line=279))
        if "block_k 128 x 4 stages" in times:
            points.append(kb.point(p, times["block_k 128 x 4 stages"], times["block_k 256 x 3 stages"],
                                   labels=("block_k 128 x 4 stages", "block_k 256 x 3 stages"),
                                   claim=None, original=True, line=279))
        if "block_k 128 x 6 stages" in times:
            points.append(kb.point(p, times["block_k 128 x 6 stages"], times["block_k 256 x 4 stages"],
                                   labels=("block_k 128 x 6 stages", "block_k 256 x 4 stages"),
                                   claim="a", original=False, line=279))
        if "block_k 256 x 2 stages (again)" in times:
            points.append(kb.point(p, times[a], times["block_k 256 x 2 stages (again)"],
                                   labels=(a, "block_k 256 x 2 stages (again)"), control=True, line=279))
        notes.append(f"{n}x{k} m={m} snr {snr}")

    # ---- line 281: stages at a fixed tile -----------------------------------------------------------------------
    # (n, k, m, block_m, block_n, block_k, split_k, stages to race, original?)
    series = [
        (6144, 16384, 8, 16, 32, 256, 4, (2, 3, 4), True),   # E66's deployed tile t16x32x256 split-K 4 (grid 768)
        (6144, 16384, 8, 16, 64, 128, 4, (2, 3, 4, 5), True),  # E67's t16x64x128 split-K 4 (grid 384); 4 -> 5 crosses 81920 B
        (2048, 16384, 8, 16, 64, 256, 4, (2, 3, 4), True),   # grid 128: every depth co-resident
        (4096, 7168, 64, 16, 64, 128, 4, (2, 3, 4, 5), False),  # m=64, grid 1024
        (16384, 2048, 8, 16, 64, 128, 1, (2, 3, 4, 6), False),   # K=2048, 16 K steps
    ]
    for n, k, m, bm, bn, bk, ks, depths, orig in series:
        runs = {f"stages {s}": c.hgemm(bm, bn, bk, s, ks, 1, 2, 1) for s in depths}
        times, snr = c.race(n, k, m, runs)
        notes.append(f"{n}x{k} m={m} t{bm}x{bn}x{bk} snr {snr}")
        for s0, s1 in zip(depths, depths[1:]):
            p = place(n, k, m, bm, bn, ks, block_k=bk,
                      wg_per_cu=f"{per_cu(bm, bn, bk, s0)}->{per_cu(bm, bn, bk, s1)}",
                      lds_bytes=f"{lds(bm, bn, bk, s0)}->{lds(bm, bn, bk, s1)}")
            grid = p["grid"]
            leaves = grid <= 256 * per_cu(bm, bn, bk, s0) and grid > 256 * per_cu(bm, bn, bk, s1)
            # arm a is the deeper ring: it should lose on the step that leaves the grid no longer co-resident,
            # win on 2 -> 3 ("a third stage usually paid"), and tie further on ("under 1.3%")
            claim = "b" if leaves else "a" if s0 == 2 else "tie"
            points.append(kb.point(p, times[f"stages {s1}"], times[f"stages {s0}"],
                                   labels=(f"stages {s1}", f"stages {s0}"), claim=claim,
                                   original=orig, line=281))
        if 4 in depths and 2 in depths:
            p = place(n, k, m, bm, bn, ks, block_k=bk, step="2->4")
            points.append(kb.point(p, times["stages 4"], times["stages 2"], labels=("stages 4", "stages 2"),
                                   claim="a" if orig else None, original=orig, line=281))
    return {"points": points, "notes": notes,
            "finding": "aiter split-K HGEMM at small m, B cold: block_k and stage count raced one knob at a time"}
