"""patterns/low_cu_utilization.md, "Rule out first", line 34 (E1, E2):
"A streaming row. Fewer tiles than CUs is necessary for starvation, not sufficient: a cold, read-once B stream
can be HBM-bound with fewer blocks than CUs, and then more blocks do not pay (split-K and narrower tiles tie or lose)
(S14) (field, E1). Compare the row with a plain streaming read of the same bytes before ruling more blocks out:
where split 1 read B well below it, split-K won (field, E2)"

Arms: the MFMA tile path of the delivered gemm_n6144_k16384 FlyDSL kernel (bcdd859c59f09017), its builder's
split_k and tile_n knobs set per arm (splitk/kernel.py, configure()); the streaming reference is the same kernel's
B-strip path (one strip of B per CU, 256 workgroups, no MFMA tile grid). Bf16 in and out, fp32 partials folded by the
last split to arrive (not fp32 atomics as in E1's HIP kernel, which is not on this machine).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "patterns__low_cu_utilization__02_rule_out_first", "page": "patterns/low_cu_utilization.md",
        "statements": [34]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
HERE = Path(__file__).resolve().parent
M = 8
# (n, k): original E1 place, then fewer tiles / smaller B / fewer K steps
SHAPES = [(6144, 16384), (4096, 8192), (2048, 2048), (1024, 4096)]
BM, WM, WN, ST = 32, 2, 2, 8


def arm(n, k, bn, split, skinny=False, wm=WM, wn=WN):
    mod = kb.load_dir(HERE / "splitk")
    mod.configure(n, k, (BM, bn, wm, wn, ST, split, 1), skinny=skinny)
    return mod


def run():
    points, notes = [], []
    for n, k in SHAPES:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": M}]))
        case = task.cases[0]
        m = int(kb._case_axes(case)["m"])
        tiles = n // 32
        arms = {f"tile 32x32, split-K 1 ({tiles} wg)": arm(n, k, 32, 1),
                f"tile 32x32, split-K 2 ({2*tiles} wg)": arm(n, k, 32, 2),
                f"tile 32x32, split-K 4 ({4*tiles} wg)": arm(n, k, 32, 4),
                "B strip per CU, 256 wg (streaming read)": arm(n, k, 32, 1, skinny=True)}
        arms[f"tile 32x16, split-K 1 ({n//16} wg)"] = arm(n, k, 16, 1, wm=2, wn=1)
        if n % 96 == 0:
            arms[f"tile 32x96, split-K 1 ({n//96} wg)"] = arm(n, k, 96, 1)
        runs = {}
        for label, mod in arms.items():
            try:
                acc = kb.accuracy(task, mod.run, case)
            except Exception as error:  # a builder assertion: this arm does not exist at this shape
                notes.append(f"n={n},k={k} {label}: not built ({type(error).__name__}: {error})")
                continue
            snr = min(v["snr_db"] for v in acc.values()) if isinstance(acc, dict) and all(isinstance(v, dict) for v in acc.values()) else None
            notes.append(f"n={n},k={k} {label}: {acc}")
            if snr is not None and snr < 40:
                continue
            runs[label] = mod.run
        if (n, k) == (6144, 16384):
            runs["control: tile 32x32, split-K 1, again"] = arms[f"tile 32x32, split-K 1 ({tiles} wg)"].run
        t = kb.time_kernels(task, case, runs)
        s1, s2, s4 = (f"tile 32x32, split-K {s} ({s*tiles} wg)" for s in (1, 2, 4))
        strip = "B strip per CU, 256 wg (streaming read)"
        place = {"op": "gemm", "m": m, "n": n, "k": k}
        orig = (n, k) == (6144, 16384)
        for sx, said in ((s2, "a"), (s4, "tie")):  # E1: split-K 2 +12.6% time, split-K 4 a tie
            if sx in t and s1 in t:
                points.append(kb.point(dict(place, tiles=tiles), t[s1], t[sx], labels=(s1, sx),
                                       claim=said if orig else None, original=orig, line=34))
        b16 = next((l for l in t if "32x16" in l), None)
        if b16 and s1 in t:  # E1: 16-wide N tiles +13.9% time
            points.append(kb.point(place, t[s1], t[b16], labels=(s1, b16), claim="a" if orig else None,
                                   original=orig, line=34))
        if strip in t and s1 in t:
            points.append(kb.point(place, t[strip], t[s1], labels=(strip, s1), line=34))
        b96 = next((l for l in t if "32x96" in l), None)
        if b96 and s1 in t:
            points.append(kb.point(place, t[s1], t[b96], labels=(s1, b96), line=34))
        for label in t:
            gbps = kb._at_case([n * k * 2 / us / 1e3 for us in t[label]], case)
            points.append(kb.value(place, gbps, what=f"B read rate, GB/s: {label}", unit="GB/s", line=34))
        if orig:
            points.append(kb.point(place, t[s1], t["control: tile 32x32, split-K 1, again"],
                                   labels=(s1, "control: tile 32x32, split-K 1, again"), control=True, line=34))
    return {"points": points, "notes": notes,
            "finding": "split-K against split 1 at m=8 on the delivered kernel's MFMA tile path, by shape"}


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1, default=str)[:4000])
