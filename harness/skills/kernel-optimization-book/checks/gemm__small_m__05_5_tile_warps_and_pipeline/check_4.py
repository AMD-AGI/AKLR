"""gemm/small_m.md section 5, lines 264 (E60) and 267 (E61), on aiter's FlyDSL HGEMM (gemm_a16w16_gfx950 'ft').

line 264: "Splitting the K dimension across warps needs an LDS reduction; splitting N across warps does not. The
number of K-warps is per shape and tracks block_k (at most block_k / 32, where 32 is the K of the bf16 MFMA atom).
(E60) Moving warps from K to N cut kernel time 1.0% and raised SNR from 50.8 to 94.8 dB." (q_b (8, 16384, 2048))

line 267: "Race the number of N-waves, odd counts included. (E61) 3 N-waves (192 threads) over a 96-wide tile beat
2 by 5-8% at M 80-112; 6 waves against 4 moved within +-2%, at different stage counts." (N 6144 x K 7168)

Arms: one knob of aiter's builder changed per pair (waves m x n x k); SNR of each against the baseline (torch, bf16
out) is a value point.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/exp")
import kbcheck as kb
import common as c

META = {"order": "gemm__small_m__05_5_tile_warps_and_pipeline", "page": "gemm/small_m.md", "statements": [264, 267]}


def run():
    points, notes = [], []

    # ---- line 264: two waves along N against two along K, same tile, same everything else --------------------------
    # (n, k, m, block_m, block_n, block_k, stages, split_k, original?)
    for n, k, m, bm, bn, bk, st, ks, orig in [
        (16384, 2048, 8, 16, 64, 128, 4, 1, True),    # q_b (8, 16384, 2048)
        (6144, 16384, 8, 16, 64, 256, 3, 4, False),   # o_proj, long K, split-K 4
        (2048, 7168, 1, 16, 32, 256, 3, 4, False),    # m=1, narrow tile
        (4096, 7168, 64, 64, 64, 128, 3, 1, False),   # m=64, one 64x64 tile in M
    ]:
        n_arm, k_arm = "2 waves along N (w1x2x1)", "2 waves along K, LDS reduction (w1x1x2)"
        runs = {n_arm: c.hgemm(bm, bn, bk, st, ks, 1, 2, 1), k_arm: c.hgemm(bm, bn, bk, st, ks, 1, 1, 2)}
        if orig:
            runs[n_arm + " (again)"] = runs[n_arm]
        times, snr = c.race(n, k, m, runs)
        notes.append(f"n{n} k{k} m={m} snr {snr}")
        place = {"op": "gemm", "n": n, "k": k, "m": m, "tile": f"{bm}x{bn}x{bk}", "stages": st, "split_k": ks}
        points.append(kb.point(place, times[n_arm], times[k_arm], labels=(n_arm, k_arm), claim="a" if orig else None,
                               original=orig, line=264))
        for label in (n_arm, k_arm):
            points.append(kb.value({**place, "arm": label}, [snr[label]], what="SNR against the baseline",
                                   unit="dB", claimed={n_arm: 94.8, k_arm: 50.8}[label] if orig else None,
                                   original=orig, line=264))
        if orig:
            points.append(kb.point(place, times[n_arm], times[n_arm + " (again)"], labels=(n_arm, n_arm + " (again)"),
                                   control=True, line=264))

    # ---- line 267: 3 against 2 waves along N over a 96-wide tile; 6 against 4 (2 along M) over 96 x 96 ----------------
    for n, k, m, orig in [(6144, 7168, 80, True), (6144, 7168, 96, True), (6144, 7168, 112, True),
                          (6144, 7168, 16, False), (2304, 1536, 96, False), (1536, 7168, 96, False)]:
        three, two = "3 waves along N (192 threads)", "2 waves along N (128 threads)"
        runs = {three: c.hgemm(48, 96, 64, 4, 1, 1, 3, 1), two: c.hgemm(48, 96, 64, 4, 1, 1, 2, 1)}
        if m == 96:
            six, four = "6 waves, 2 x 3 (384 threads)", "4 waves, 2 x 2 (256 threads)"
            runs[six] = c.hgemm(96, 96, 64, 4, 1, 2, 3, 1)
            runs[four] = c.hgemm(96, 96, 64, 4, 1, 2, 2, 1)
        times, snr = c.race(n, k, m, runs)
        notes.append(f"n{n} k{k} m={m} snr {snr}")
        place = {"op": "gemm", "n": n, "k": k, "m": m, "tile": "48x96x64", "stages": 4}
        points.append(kb.point(place, times[three], times[two], labels=(three, two), claim="a" if orig else None,
                               original=orig, line=267))
        if m == 96:
            points.append(kb.point({**place, "tile": "96x96x64"}, times[six], times[four], labels=(six, four),
                                   claim="tie" if orig else None, original=orig, line=267))
    return {"points": points, "notes": notes,
            "finding": "aiter HGEMM: waves along N against along K, and 3 against 2 (6 against 4) N-waves"}
