"""gemm/wait_free_fold.md, § How to write it, line 48 (evidence E11, E16):
"Use monotonic ordering on the swap, since step 2 already acknowledged the data: (E11) with acq_rel the compiler
put `buffer_wbl2 sc1` and `buffer_inv sc1` around every swap, and m=64 took 23.30 µs against 12.87 on another bf16
GEMM (N=2048, K=7168). (E16) Agent-scope fences around the arrival in place of the scoped stores and loads cost
about as much at m 1024-4096: at N=256, K=6144, m=1024 24.7 against 14.0 µs (same build otherwise); ..."

Arms (each differs from the delivered kernel in one thing only; variants built by editing the delivered source):
  - "monotonic counter atomics" = the delivered kernel;
  - "acq_rel counter atomics" = the same with every arrival atomic acq_rel (cmpxchg failure ordering acquire);
  - "agent fences, plain partial stores/loads" = partial stores/loads without sc1, an agent release fence after
    the stores and an agent acquire fence before the folding split's loads (N=256 kernel only).
Kernels: N=2048 K=7168 7e5f4576d129c6d7 (split 4, launch-tagged reset-then-add counter per (tile, wave)) at m 56, 70
at m 21, 56, 70, 126 and split 2 at m=196 (m=64 runs torch.matmul in that kernel); N=256 K=6144 e144986609f2bd34 (m=512 split 2 exchange, m 1024/2048 split 4
compare-and-swap chain); N=64 K=4096 1ceb094e60e8e93a (m=4096 split 4 reset-then-add).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__wait_free_fold__01_how_to_write_it", "page": "gemm/wait_free_fold.md", "statements": [48]}
HERE = Path(__file__).resolve().parent
T = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
I = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"
MONO, ACQ, FENCE = "monotonic counter atomics", "acq_rel counter atomics", "agent fences, plain partial stores/loads"


def _ok(task, run, case, floor=40.0):
    try:
        r = kb.accuracy(task, run, case)["out"]
    except AssertionError as error:  # a configuration the builder does not cover
        return False, {"error": repr(error)}
    return r.get("snr_db", -1) >= floor and r.get("nonfinite_match", False), r


def run():
    points, notes = [], []
    places = [
        (2048, 7168, [21, 56, 70, 126], "gemm_n2048_k7168/7e5f4576d129c6d7", "n2048_acqrel", None, "split 4, counter per (tile, wave), reset-then-add"),
        (2048, 7168, [196], "gemm_n2048_k7168/7e5f4576d129c6d7", "n2048_acqrel", None, "split 2, counter per (tile, wave), reset-then-add"),
        (256, 6144, [512, 1024], "gemm_n256_k6144/e144986609f2bd34", "n256_acqrel", "n256_fence", None),
        (64, 4096, [4096], "gemm_n64_k4096/1ceb094e60e8e93a", "n64_acqrel", None, "split 4, 64x64 tiles, reset-then-add"),
    ]
    for n, k, ms, impl, acq_dir, fence_dir, arrival in places:
        task = kb.Task(kb.schema_text(T, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
        mono = kb.load_impl(I + impl + ".json")
        mono2 = kb.load_impl(I + impl + ".json")
        acq = kb.load_dir(HERE / acq_dir)
        fence = kb.load_dir(HERE / fence_dir) if fence_dir else None
        for case in task.cases:
            m = int(case.split("=")[1])
            arr = arrival or ("split 2, exchange per wave" if m <= 512 else "split 4, compare-and-swap chain per tile")
            arms = {MONO: mono.run, ACQ: acq.run}
            if fence:
                arms[FENCE] = fence.run
            if (n, m) == (256, 1024):
                arms[MONO + " (copy)"] = mono2.run
            good = {}
            for label, fn in arms.items():
                ok, r = _ok(task, fn, case)
                notes.append(f"n={n} k={k} {case} {label}: snr {r.get('snr_db')}")
                if ok:
                    good[label] = fn
            if MONO not in good:
                continue
            times = kb.time_kernels(task, case, good)
            place = {"op": "gemm", "n": n, "k": k, "m": m, "arrival": arr}
            if ACQ in times:
                points.append(kb.point(place, times[MONO], times[ACQ], labels=(MONO, ACQ), claim="a",
                                       original=False, line=48))
            if FENCE in times:
                points.append(kb.point(place, times[MONO], times[FENCE], labels=("sc1 partial stores/loads", FENCE),
                                       claim="a", original=(n, k, m) == (256, 6144, 1024), line=48))
            if MONO + " (copy)" in times:
                points.append(kb.point(place, times[MONO], times[MONO + " (copy)"], labels=(MONO, MONO + " (copy)"),
                                       control=True, line=48))
    return {"points": points, "finding": "monotonic vs acq_rel arrival atomics and sc1 vs agent fences, paired",
            "notes": notes}
