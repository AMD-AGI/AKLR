"""gemm/small_m.md § 4. Split-K, lines 162 and 232 (split-K hand-offs on streams limited to part of the CUs).

162: "No result may depend on a split that is not running. A split that polls a flag, a counter or a tagged partial
until another split has written assumes that split is already running. On a stream limited to part of the CUs, or
beside another process, it may not be ... (E106)"
232: "A fully co-resident grid hides a broken split-K hand-off. (E57) ... Test the reduction on a grid larger than
one dispatch round and on a stream limited to part of the CUs."

E106's kernel (polls capped, then NaN) is not on this machine. What is measured here: the split-K kernels that are,
on streams masked to 16, 64, 128 and 256 CUs, at grids larger than one dispatch round:
- aiter's FlyDSL 'ft' kernel at split-K 4 and 8: splits 1..s-1 spin, uncapped, on split 0's launch-tagged signal
  (split index = block_idx.y, so every split 0 is dispatched before any split that waits for it);
- the A/B lane p1A's kernel (copy in p1A/): at m=16 its splits fold by launch-tagged slots kept in one XCD's L2,
  correct only while every split of a tile runs on one XCD (the dispatcher's round-robin); at m=128 an arrival
  counter (wait-free).
Each case runs in its own process without AKLR's kernel tracer (cumask_probe.py), whose queue intercept drops a
stream's CU mask. Readings: calls with an output off the fp32 reference by more than 8 bf16 ulps of its largest
value (a lost or stale partial), calls with NaN, the slowest call's wall time (ms, a hang shows here).
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, "/exp")
HERE = os.path.dirname(os.path.abspath(__file__))
import kbcheck as kb

META = {"order": "gemm__small_m__04_4_split_k", "page": "gemm/small_m.md", "statements": [162, 232]}
CASES = [("aiter_ft_sk4", 512, 6144, 16384), ("aiter_ft_sk8", 16, 2048, 7168), ("aiter_ft_sk8", 256, 2048, 7168),
         ("p1A_m16", 16, 896, 7168), ("p1A_m128", 128, 896, 7168)]


def run():
    kb.take_gpu()
    points, notes = [], []
    for name, m, n, k in CASES:
        env = dict(os.environ, KBCHECK_NO_TRACER="1")
        try:
            done = subprocess.run([sys.executable, os.path.join(HERE, "cumask_probe.py"), name, str(m), str(n),
                                   str(k)], env=env, capture_output=True, text=True, timeout=240)
            line = [x for x in done.stdout.splitlines() if x.startswith("RESULT ")]
            if not line:
                notes.append(f"{name} m={m}: no result: {done.stderr[-400:]}")
                continue
            result = json.loads(line[0][len("RESULT "):])
        except subprocess.TimeoutExpired:
            notes.append(f"{name} m={m}: HUNG (no result in 240 s)")
            points.append(kb.value({"op": "gemm", "n": n, "k": k, "m": m, "kernel": name}, [240000.0],
                                   what="slowest call, ms (hung)", unit="ms", line=162))
            continue
        for cus, r in result.items():
            place = {"op": "gemm", "n": n, "k": k, "m": m, "kernel": name, "cus": int(cus)}
            points.append(kb.value(place, [float(r["wrong"])], what=f"calls of {r['tries']} off the reference",
                                   unit="calls", line=232))
            points.append(kb.value(place, [float(r["nan"])], what=f"calls of {r['tries']} with NaN", unit="calls",
                                   line=162))
            points.append(kb.value(place, [r["slowest_ms"]], what="slowest call wall time, ms", unit="ms",
                                   line=162))
            points.append(kb.value(place, [r["median_ms"]], what="median call wall time, ms (shows the mask acts)",
                                   unit="ms", line=162))
        notes.append(f"{name} m={m} n={n} k={k}: {result}")
    return {"points": points, "notes": notes,
            "finding": "split-K kernels here (a spinning wait on a split dispatched first; an XCD-local tagged "
                       "fold; an arrival counter) on CU-masked streams"}


if __name__ == "__main__":
    r = run()
    print("\n".join(r["notes"]))
