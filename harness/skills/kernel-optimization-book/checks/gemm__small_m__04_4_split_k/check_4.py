"""gemm/small_m.md § 4. Split-K, lines 215 and 217 (partials' packing and scope), on a split-K kernel that is here.

215: "Race fp32 partials rounded to their top 24 bits, four packed in three dwords (25% fewer plane bytes, error
<= 2^-16 of each partial). (E51) 4.5-4.9% at M ~ 112, nothing at M <= 16; within 1 bf16 ulp unless the sum cancels."
217: "Coherence scope of the partials on gfx950: ... (E52) On three split-K rows of one tuning run, sc0 sc1 on every
partial read 4.7-8.8% slower than agent scope (sc1) ...; On two other kernels it was not slower: (E53) ... Race the
scope. Agent scope suffices across XCDs."

Kernel: the A/B lane p1A's N 896, K 7168 kernel (copied from /shared/ab_kernels/p1A to p1A/), its split-K builder
_build_sr with FOLD 2 (per-split planes, one launch-tagged arrival counter per tile and wave, the last arrival folds
in split order) and MAP 1 (split x % S on XCD x: every tile's splits on different XCDs). Knobs raced, one at a time:
PK (0: fp32 partials, 1: 24-bit packed, 2: bf16) and the scope of the plane stores and loads (CPOL_SYS: sc0 sc1, the
kernel's own, against sc1 alone, agent scope). E51's kernel was N 8448 x K 7168; this one is N 896.
"""
import os
import sys

sys.path.insert(0, "/exp")
HERE = os.path.dirname(os.path.abspath(__file__))
import kbcheck as kb

META = {"order": "gemm__small_m__04_4_split_k", "page": "gemm/small_m.md", "statements": [215, 217]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
N, K = 896, 7168
# m -> (TM, TN, S, R, WM, WN, BM) with FOLD 2, MAP 1
TILES = {16: (16, 32, 8, 8, 1, 2, 1), 64: (64, 32, 8, 8, 4, 2, 1), 128: (64, 64, 8, 6, 4, 2, 1),
         256: (64, 64, 4, 7, 4, 2, 1)}
_MOD = None


def _mod():
    global _MOD
    if _MOD is None:
        _MOD = kb.load_dir(os.path.join(HERE, "p1A"))
    return _MOD


class knob:
    """A module global of the kernel set for the duration of a block."""

    def __init__(self, mod, name, value):
        self.mod, self.name, self.value = mod, name, value

    def __enter__(self):
        self.saved = getattr(self.mod, self.name)
        setattr(self.mod, self.name, self.value)

    def __exit__(self, *exc):
        setattr(self.mod, self.name, self.saved)


def variant(m, pk, cpol_sys=1 | 16):
    mod = _mod()
    tm, tn, s, r, wm, wn, bm = TILES[m]
    # CPOL_SYS is read both while _build_sr runs and while the kernel traces, which FlyDSL does at the first call:
    # it is set around the build and around every call (a no-op after the first), never left set between them
    with knob(mod, "CPOL_SYS", cpol_sys):
        launch, ws_bytes = mod._build_sr(m, N, K, tm, tn, s, r, wm, wn, bm, pk, 4, 2, 1)
        exe = mod.flyc.compile[mod._COMPILE_HINTS](launch)

    def run(*, a, b, trans_b=True, bias=None, out_dtype=None, out=None):
        stream = mod.fx.Stream(mod.torch.cuda.current_stream(a.device))
        ws = mod.torch.empty(ws_bytes, dtype=mod.torch.uint8, device=a.device)
        with knob(mod, "CPOL_SYS", cpol_sys):
            exe(mod._ptr_arg(out), mod._ptr_arg(a), mod._ptr_arg(b), mod._ptr_arg(ws), stream)
    return run


def run():
    points, notes = [], []
    control = False
    for m in (16, 64, 128, 256):
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": N, "k": K}, workloads=[{"m": m}]))
        case = task.cases[0]
        v = {"fp32 partials, sc0 sc1": variant(m, 0), "24-bit packed partials, sc0 sc1": variant(m, 1),
             "bf16 partials, sc0 sc1": variant(m, 2), "24-bit packed partials, sc1 (agent)": variant(m, 1, 16)}
        good = {}
        for label, fn in v.items():
            acc = kb.accuracy(task, fn, case)["out"]
            notes.append(f"m={m} {label}: snr {acc['snr_db']:.1f} dB, max diff {acc['max_abs_diff']}")
            if acc["snr_db"] >= 40 and acc["nonfinite_match"]:
                good[label] = fn
        if not control:
            good["fp32 partials, sc0 sc1 (again)"] = v["fp32 partials, sc0 sc1"]
        times = kb.time_kernels(task, case, good)
        notes.append(f"m={m} medians: " + ", ".join(f"{k} {sorted(t)[len(t) // 2]:.2f}" for k, t in times.items()))
        base = {"op": "gemm", "n": N, "k": K, "m": m, "split_k": TILES[m][2], "fold": "arrival counter, MAP 1"}
        a, b = "24-bit packed partials, sc0 sc1", "fp32 partials, sc0 sc1"
        if a in times and b in times:
            points.append(kb.point({**base, "knob": "partial packing"}, times[a], times[b], labels=(a, b),
                                   claim="a" if m >= 112 else "tie", line=215))
        c = "bf16 partials, sc0 sc1"
        if a in times and c in times:
            points.append(kb.point({**base, "knob": "partial packing"}, times[a], times[c], labels=(a, c),
                                   claim=None, line=215))
        d = "24-bit packed partials, sc1 (agent)"
        if a in times and d in times:
            points.append(kb.point({**base, "knob": "partials scope"}, times[d], times[a], labels=(d, a),
                                   claim="a", line=217))
        if b + " (again)" in times:
            points.append(kb.point(base, times[b], times[b + " (again)"], labels=(b, b + " (again)"),
                                   control=True, line=215))
            control = True
    return {"points": points, "notes": notes,
            "finding": "24-bit packed against fp32 and bf16 partials, and sc1 against sc0 sc1 on the planes, on "
                       "one split-K kernel with an arrival fold at N 896, K 7168"}


if __name__ == "__main__":
    r = run()
    for p in r["points"]:
        print(p["line"], p["place"], p.get("labels"), round(p["ratio"], 4), p.get("winner"), p.get("claim"))
    print("\n".join(r["notes"]))
