"""gemm/small_m.md section 5, line 269 (E118, E119) and the private-ring clause of line 281.

line 269: "At small m, race fewer waves per workgroup on kernels that split K over their waves. (E118) At N=4096,
K=2048, 4 waves instead of 8 were 3.9-4.4% faster at m 8-16 (2 waves 2.6-3.6%); ... (E119) At N=512, K=4096 ...
2 waves beat 4 and 8 at m=64 ... and m=32 ...; at N=2048, K=7168 ... the best 1- and 2-wave configurations beat
every 4-wave one at m=16 ... and m=32."

line 281 (clause): "the final small-m kernels with private rings at N 1024-2048 keep 6-10 slots per wave at m <= 32
and 2-6 at m 64-128: race the depth per m."

Arms:
- the delivered n4096_k2048 kernel's own builder (n4096/kernel.py, delivered source plus make_run): waves split K
  (wk) over a 16 x 16 tile, A and B in LDS rings; the delivered m <= 16 row is 4 waves (1, 1, 4); the variants
  change only the wave count along K (8: (1, 1, 8); 2: (1, 1, 2));
- the delivered n1024_k7168 builder (skw/kernel.py, delivered source plus make_run): W waves split K over a 16 x TN
  tile, each with a private R-slot LDS ring; run at other N and K, only W (or R) changed.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/exp")
import kbcheck as kb
import common as c

META = {"order": "gemm__small_m__05_5_tile_warps_and_pipeline", "page": "gemm/small_m.md", "statements": [269, 281]}


def run():
    points, notes = [], []
    n4096 = kb.load_dir(os.path.join(c.HERE, "n4096"))

    # ---- line 269 at its original place: the n4096_k2048 builder, waves along K ------------------------------------
    rows = {
        8: {"4 waves split K (delivered)": (16, 256, 4, 8, (3, 1), 1, (1, 1, 4), 8, False),
            "8 waves split K": (16, 256, 8, 8, (3, 1), 1, (1, 1, 8), 8, False),
            "2 waves split K": (16, 256, 2, 8, (3, 1), 1, (1, 1, 2), 8, False)},
        16: {"4 waves split K (delivered)": (16, 256, 4, 8, (3, 1), 1, (1, 1, 4), 8, False),
             "8 waves split K": (16, 256, 8, 8, (3, 1), 1, (1, 1, 8), 8, False),
             "2 waves split K": (16, 256, 2, 8, (3, 1), 1, (1, 1, 2), 8, False)},
        64: {"4 waves 2x2, no K split (delivered)": (32, 128, 4, 4, (5, 2), 2, (2, 2, 1), 14, True),
             "8 waves 2x2x2, K split 2": (32, 128, 8, 4, (5, 2), 2, (2, 2, 2), 14, True)},
    }
    for m, arms in rows.items():
        runs = {label: n4096.make_run(cfg) for label, cfg in arms.items()}
        if m == 8:
            runs["4 waves split K (delivered, again)"] = runs["4 waves split K (delivered)"]
        times, snr = c.race(4096, 2048, m, runs)
        notes.append(f"n4096 k2048 m={m} snr {snr}")
        place = {"op": "gemm", "n": 4096, "k": 2048, "m": m, "kernel": "n4096_k2048 builder"}
        labels = list(arms)
        base = labels[0]
        pairs = [(base, other) if "8 waves" in other else (other, base) for other in labels[1:]]
        if "2 waves split K" in arms:
            pairs.append(("2 waves split K", "8 waves split K"))
        for fewer, more in pairs:
            # E118 at this place: 4 and 2 waves both beat 8; 2 against 4 was within 1% (no direction claimed)
            claim = None if (fewer, more) == ("2 waves split K", base) or m > 16 else "a"
            points.append(kb.point(place, times[fewer], times[more], labels=(fewer, more),
                                   claim=claim, original=m <= 16, line=269))
        if m == 8:
            points.append(kb.point(place, times[base], times["4 waves split K (delivered, again)"],
                                   labels=(base, "4 waves split K (delivered, again)"), control=True, line=269))

    # ---- line 269 at E119's place: the delivered n512_k4096 builder (TM, MB, TN, W, R), W waves split K ------------
    n512 = kb.load_dir(os.path.join(c.HERE, "n512"))
    # m=64: the delivered m=64 path is written for 2 waves (its output is wrong at 4), so the wave count is raced on
    # the packed path, with the delivered m=64 path as one more arm
    for m, (tm, mb, tn, _, r), ws in ((32, (8, 4, 8, 2, 4), (1, 2, 4, 8)), (64, (16, 4, 8, 2, 4), (2, 4, 8))):
        two = "2 waves split K" + (" (delivered)" if m == 32 else ", packed path")
        runs = {(two if w == 2 else f"{w} waves split K" + ("" if m == 32 else ", packed path")):
                n512.make_run((tm, mb, tn, w, r), packed=True) for w in ws}
        if m == 64:
            runs["2 waves split K, loads 10 windows ahead (delivered)"] = n512.make_run((tm, mb, tn, 2, r))
        times, snr = c.race(512, 4096, m, runs)
        notes.append(f"n512 builder m={m} snr {snr}")
        place = {"op": "gemm", "n": 512, "k": 4096, "m": m, "kernel": f"n512_k4096 builder {tm}x{tn} tile, R={r}"}
        for other in runs:
            if other == two or other not in times or two not in times or "delivered" in other and m == 64:
                continue
            one = other.startswith("1 ")
            fewer, more = (other, two) if one else (two, other)
            points.append(kb.point(place, times[fewer], times[more], labels=(fewer, more), claim="b" if one else "a",
                                   original=True, line=269))
        if m == 64:
            d = "2 waves split K, loads 10 windows ahead (delivered)"
            for other in ("4 waves split K, packed path", "8 waves split K, packed path"):
                if other in times and d in times:
                    points.append(kb.point(place, times[d], times[other], labels=(d, other), claim="a",
                                           original=True, line=269))

    # ---- line 269 elsewhere: the skw builder, W = 2 / 4 / 8 waves splitting K, the rest fixed -----------------------
    # (n, k, m, TN, R, TM, TME, ROT)
    skw_places = [
        (1024, 7168, 8, 4, 6, 16, None, 0),     # the delivered m=8 row is W=4
        (2048, 2048, 8, 4, 4, 16, None, 0),     # R <= K lines a wave at 8 waves
        (6144, 1536, 8, 16, 3, 16, None, 0),     # large N: 384 workgroups; R <= 3 K lines a wave at 8 waves
        (1024, 7168, 128, 16, 4, 32, None, 27),  # the delivered m=128 row is W=4
    ]
    for n, k, m, tn, r, tm, tme, rot in skw_places:
        runs = {f"{w} waves split K": c.skw().make_run((w, tn, r, tm, tme, rot)) for w in (2, 4, 8)}
        times, snr = c.race(n, k, m, runs)
        notes.append(f"skw n{n} k{k} m={m} snr {snr}")
        place = {"op": "gemm", "n": n, "k": k, "m": m, "kernel": f"skw 16x{tn} tile, R={r} slots a wave",
                 "grid": -(-m // tm) * (n // tn)}
        for fewer, more in (("4 waves split K", "8 waves split K"), ("2 waves split K", "4 waves split K")):
            if fewer not in times or more not in times:
                continue
            points.append(kb.point(place, times[fewer], times[more], labels=(fewer, more),
                                   claim="a" if m <= 64 and more.startswith("8") else None, original=False,
                                   line=269))

    # ---- line 281: depth of the private ring per wave, skw at n1024 k7168 (delivered: R=6 at m 8-64, 4 at 128) ----
    for m, tn, tm, rot, depths in ((8, 4, 16, 0, (2, 4, 6, 10)), (64, 16, 16, 1, (2, 4, 6, 10)),
                                   (128, 16, 32, 27, (2, 4, 6))):
        runs = {f"{r} slots a wave": c.skw().make_run((4, tn, r, tm, None, rot)) for r in depths}
        times, snr = c.race(1024, 7168, m, runs)
        notes.append(f"skw ring depth n1024 k7168 m={m} snr {snr}")
        for r0, r1 in zip(depths, depths[1:]):
            if f"{r0} slots a wave" not in times or f"{r1} slots a wave" not in times:
                continue
            place = {"op": "gemm", "n": 1024, "k": 7168, "m": m, "kernel": f"skw 4 waves, 16x{tn} tile",
                     "step": f"R {r0}->{r1}"}
            points.append(kb.point(place, times[f"{r1} slots a wave"], times[f"{r0} slots a wave"],
                                   labels=(f"{r1} slots a wave", f"{r0} slots a wave"), claim=None, line=281))
    return {"points": points, "notes": notes,
            "finding": "waves per workgroup (K split) and private ring depth raced on two delivered small-m builders"}
