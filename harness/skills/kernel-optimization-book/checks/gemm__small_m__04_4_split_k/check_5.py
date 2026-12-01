"""gemm/small_m.md § 4. Split-K, line 179 (spacing of the tiles' arrival counters).

179: "Race the spacing of the tiles' counters. (E34) Adjacent-dword counters put a whole launch on two cache lines
and cost 1.1-2.5 us. At 8 B against 64-256 B apart a reset-then-add counter read slower and a plain add did not;
two tiles' counters, or one tile's per-wave words, may share a 128 B line."

Kernel: the A/B lane p1A's N 896, K 7168 kernel (copy in p1A/), split-K builder _build_sr with FOLD 2: per-split
planes and one 64-bit launch-tagged arrival counter per (tile, wave), reset by a compare-and-swap when its tag is
stale, then added to (a reset-then-add counter); the last arrival folds. CNT_STRIDE (i32 words between two
counters, read while the builder traces) is the only knob: 2 (8 B, adjacent), 16 (64 B), 32 (128 B, the kernel's
own), 64 (256 B). E34's kernel was a 2048 x 2048 split-K reduction at M=1 on a warm weight; this ruler flushes.
Every spacing is first checked for a correct output (its SNR is a point); only correct ones are timed.
"""
import os
import sys

sys.path.insert(0, "/exp")
HERE = os.path.dirname(os.path.abspath(__file__))
import kbcheck as kb

META = {"order": "gemm__small_m__04_4_split_k", "page": "gemm/small_m.md", "statements": [179]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
N, K = 896, 7168
# m -> (TM, TN, S, R, WM, WN, BM, PK, CF, FOLD, MAP): FOLD 2 everywhere
CFG = {16: (16, 32, 8, 8, 1, 2, 1, 2, 4, 2, 1), 128: (64, 64, 8, 6, 4, 2, 1, 2, 4, 2, 1),
       256: (64, 64, 4, 7, 4, 2, 1, 2, 4, 2, 1)}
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


def variant(m, stride):
    mod = _mod()
    # CNT_STRIDE sizes the workspace while _build_sr runs and places the counters while the kernel traces, which
    # FlyDSL does at the first call: it is set around the build and around every call
    with knob(mod, "CNT_STRIDE", stride):
        launch, ws_bytes = mod._build_sr(m, N, K, *CFG[m])
        exe = mod.flyc.compile[mod._COMPILE_HINTS](launch)

    def run(*, a, b, trans_b=True, bias=None, out_dtype=None, out=None):
        stream = mod.fx.Stream(mod.torch.cuda.current_stream(a.device))
        ws = mod.torch.empty(ws_bytes, dtype=mod.torch.uint8, device=a.device)
        with knob(mod, "CNT_STRIDE", stride):
            exe(mod._ptr_arg(out), mod._ptr_arg(a), mod._ptr_arg(b), mod._ptr_arg(ws), stream)
    return run


def run():
    points, notes = [], []
    control = False
    for m in (16, 128, 256):
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": N, "k": K}, workloads=[{"m": m}]))
        case = task.cases[0]
        v = {f"counters {4 * st} B apart": variant(m, st) for st in (2, 16, 32, 64)}
        good = {}
        for label, fn in v.items():
            acc = kb.accuracy(task, fn, case)["out"]
            notes.append(f"m={m} {label}: snr {acc['snr_db']:.1f} dB")
            snr = acc["snr_db"] if acc["snr_db"] != float("inf") else 999.0
            points.append(kb.value({"op": "gemm", "n": N, "k": K, "m": m, "split_k": CFG[m][2],
                                    "knob": "counter spacing", "spacing_B": int(label.split()[1])},
                                   [snr], what=f"output SNR against the baseline, dB ({label}; 40 = correct)",
                                   unit="dB", line=179))
            if acc["snr_db"] >= 40 and acc["nonfinite_match"]:
                good[label] = fn
        if not control:
            good["counters 128 B apart (again)"] = v["counters 128 B apart"]
        times = kb.time_kernels(task, case, good)
        notes.append(f"m={m} medians: " + ", ".join(f"{k} {sorted(t)[len(t) // 2]:.2f}" for k, t in times.items()))
        base = {"op": "gemm", "n": N, "k": K, "m": m, "split_k": CFG[m][2],
                "fold": "arrival counter (reset-then-add), MAP 1"}
        # only correct variants are timed: 8 B and 64 B read wrong outputs on this kernel (SNR points above)
        pairs = [("counters 64 B apart", "counters 8 B apart", "a"), ("counters 128 B apart", "counters 8 B apart", "a"),
                 ("counters 128 B apart", "counters 64 B apart", None),
                 ("counters 128 B apart", "counters 256 B apart", "tie")]
        for wide, other, claim in pairs:
            if wide in times and other in times:
                points.append(kb.point({**base, "knob": "counter spacing"}, times[wide], times[other],
                                       labels=(wide, other), claim=claim, line=179))
        if "counters 128 B apart (again)" in times:
            points.append(kb.point(base, times["counters 128 B apart"], times["counters 128 B apart (again)"],
                                   labels=("counters 128 B apart", "counters 128 B apart (again)"), control=True,
                                   line=179))
            control = True
    return {"points": points, "notes": notes,
            "finding": "8 B against 64/128/256 B between arrival counters on one split-K kernel at N 896, K 7168"}


if __name__ == "__main__":
    r = run()
    for p in r["points"]:
        print(p["line"], p["place"]["m"], p.get("labels"), round(p["ratio"], 4), p.get("winner"))
    print("\n".join(r["notes"]))
