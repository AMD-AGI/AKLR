"""gemm/small_m.md § 4. Split-K, line 229 (ordering the split-K hand-off: s_waitcnt against fences).

229: "Order the hand-off with the scoped stores and s_waitcnt vmcnt(0) before the counter atomic, not with fences:
an agent-scope release emits buffer_wbl2 sc1, acquire buffer_inv sc1; (E56) on a split-K hand-off the release cost
~3x, and the acquire made it slower still."

Kernel: the A/B lane p1A's N 896, K 7168 kernel, split-K builder with FOLD 2 (planes stored at sc0 sc1, s_waitcnt
vmcnt(0), then a launch-tagged arrival counter add; the last arrival folds), MAP 1. The copy in p1A_fence/ adds an
agent-scope release fence (llvm fence release syncscope("agent")) before the counter add, and optionally an
agent-scope acquire fence after it, before the folder reads the planes. E56's kernel (N 768 x K 7168 at m=14,
flags polled) is not here; this measures the same relation on a hand-off that is here.
"""
import os
import sys

sys.path.insert(0, "/exp")
HERE = os.path.dirname(os.path.abspath(__file__))
import kbcheck as kb

META = {"order": "gemm__small_m__04_4_split_k", "page": "gemm/small_m.md", "statements": [229]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
N, K = 896, 7168
CFG = {16: (16, 32, 8, 8, 1, 2, 1, 2, 4, 2, 1), 64: (64, 32, 8, 8, 4, 2, 1, 2, 4, 2, 1),
       128: (64, 64, 8, 6, 4, 2, 1, 2, 4, 2, 1), 256: (64, 64, 4, 7, 4, 2, 1, 2, 4, 2, 1)}
_MOD = None


def _mod():
    global _MOD
    if _MOD is None:
        _MOD = kb.load_dir(os.path.join(HERE, "p1A_fence"))
    return _MOD


def variant(m, rel, acq):
    mod = _mod()
    launch, ws_bytes = mod._build_sr(m, N, K, *CFG[m])
    exe = mod.flyc.compile[mod._COMPILE_HINTS](launch)

    def run(*, a, b, trans_b=True, bias=None, out_dtype=None, out=None):
        stream = mod.fx.Stream(mod.torch.cuda.current_stream(a.device))
        ws = mod.torch.empty(ws_bytes, dtype=mod.torch.uint8, device=a.device)
        # the fences are read while the kernel traces, which FlyDSL does at the first call: set around every call
        mod.FENCE_REL, mod.FENCE_ACQ = rel, acq
        try:
            exe(mod._ptr_arg(out), mod._ptr_arg(a), mod._ptr_arg(b), mod._ptr_arg(ws), stream)
        finally:
            mod.FENCE_REL = mod.FENCE_ACQ = False
    return run


def run():
    points, notes = [], []
    control = False
    plain, rel, both = ("stores + s_waitcnt, no fence", "+ agent release fence before the counter add",
                        "+ agent release and acquire fences")
    for m in (16, 64, 128, 256):
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": N, "k": K}, workloads=[{"m": m}]))
        case = task.cases[0]
        v = {plain: variant(m, False, False), rel: variant(m, True, False), both: variant(m, True, True)}
        good = {}
        for label, fn in v.items():
            acc = kb.accuracy(task, fn, case)["out"]
            notes.append(f"m={m} {label}: snr {acc['snr_db']:.1f} dB")
            if acc["snr_db"] >= 40 and acc["nonfinite_match"]:
                good[label] = fn
        if not control:
            good[plain + " (again)"] = v[plain]
        times = kb.time_kernels(task, case, good)
        notes.append(f"m={m} medians: " + ", ".join(f"{k} {sorted(t)[len(t) // 2]:.2f}" for k, t in times.items()))
        place = {"op": "gemm", "n": N, "k": K, "m": m, "split_k": CFG[m][2], "fold": "arrival counter, MAP 1",
                 "knob": "hand-off ordering"}
        for other in (rel, both):
            if plain in times and other in times:
                points.append(kb.point(place, times[plain], times[other], labels=(plain, other), claim="a",
                                       line=229))
        if rel in times and both in times:
            points.append(kb.point(place, times[rel], times[both], labels=(rel, both), claim="a", line=229))
        if plain + " (again)" in times:
            points.append(kb.point(place, times[plain], times[plain + " (again)"], labels=(plain, plain + " (again)"),
                                   control=True, line=229))
            control = True
    return {"points": points, "notes": notes,
            "finding": "release and acquire fences on a split-K arrival hand-off against s_waitcnt alone"}


if __name__ == "__main__":
    r = run()
    for p in r["points"]:
        print(p["line"], p["place"]["m"], p.get("labels"), round(p["ratio"], 4), p.get("winner"))
    print("\n".join(r["notes"]))
