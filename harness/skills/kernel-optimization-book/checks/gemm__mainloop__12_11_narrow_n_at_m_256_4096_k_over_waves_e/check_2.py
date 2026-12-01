"""gemm/mainloop.md §11 "Narrow N at M 256-4096: K over waves, each with a private LDS ring".

  line 376 (E26): "The port ... and its accompanying tuning gained +29.9%, +26.9% and +11.9%, respectively, over
           that `torch.matmul` starting kernel, not over aiter's tuned bf16 GEMM ... it fell with M at N=128 (m=256
           +54.7%, m=2048 +8.0%) and N=256 (m=1024 +1.5%) but held at 25-34% over every m at N=64" and "the result
           repeated bitwise". Arms: the delivered kernels of N=64 K=4096, N=128 K=6144, N=256 K=6144 against
           torch.matmul (torch.mm(a, b.t()), what the tuning runs started from) and AKLR's baseline (aiter).
  line 389 (E27): "at N=128, m=2048 14.46-14.52 against 15.95 or more for BK 64 and 17.41 for BK 256"
  line 393 (E37): "at N=128, m=256, 3 stages with UNROLL were 4.025% slower than 2 stages ... UNROLL at 2 stages
           was within +-0.3% of 2 stages alone"
  line 409 (E30): "Spread the fold over every thread" (measured at N=256 with all 256 threads folding columns);
           the N=128 builder's nearest knob, PRO bit 8 (wave i folds fragments i, i+KW, ... against wave 0
           folding all), at the two rows that keep it on (m=1024, 2048).
  line 405 (E29): "N=128, m=256: 12 waves 5.98-6.04 against 5.52-5.54 us for 8 ... at N=128, m=512 8 beat 4"
The N=128 arms are the N=128 delivered kernel's `_build_gemm` with its kept row, one knob changed.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__mainloop__12_11_narrow_n_at_m_256_4096_k_over_waves_e", "page": "gemm/mainloop.md",
        "statements": [376, 389, 393, 405, 409]}

ROOT = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"
N64 = ROOT + "gemm_n64_k4096/1ceb094e60e8e93a.json"
N128 = ROOT + "gemm_n128_k6144/c58e9c0252303d4c.json"
N256 = ROOT + "gemm_n256_k6144/e144986609f2bd34.json"
SNR_DB = 40.0  # the delivered kernels read about 47 dB against the baseline (bf16 output rounding)

# the N=128 kernel's kept rows: BM, BN, BK, KW, STAGES, XCD, CA, CB, UNROLL, CW, REV, SCHED, UROT, KEEP0, PRO
KEPT128 = {
    256: (8, 16, 128, 8, 2, (8, 4), 2, 2, False, 0, False, "iterative-ilp", True, False, 55),
    512: (16, 16, 128, 8, 2, (8, 4), 1, 2, False, 0, True, "max-ilp", True, True, 54),
    1024: (32, 16, 128, 4, 3, (4, 8), 3, 1, True, 1, False, "iterative-ilp", True, False, 63),
    2048: (32, 32, 128, 3, 3, (8, 4), 6, 1, True, 0, True, "iterative-ilp", False, False, 15),
}


def _text(c):
    return (f"{c[0]}x{c[1]} tile, BK {c[2]}, {c[3]} K waves, {c[4]} stages" + (", UNROLL" if c[8] else "")
            + (", fold spread over the waves" if c[14] & 8 else ", fold by wave 0"))


def _pro(c, pro):
    return c[:14] + (pro,)


def _with(c, **kw):
    c = list(c)
    for name, v in kw.items():
        c[["BM", "BN", "BK", "KW", "STAGES"].index(name) if name != "UNROLL" else 8] = v
    return tuple(c)


def torch_mm(a, b, out, **kw):
    import torch
    torch.mm(a, b.t(), out=out)


def run():
    import torch
    points, notes = [], []
    mod = kb.load_dir(kb.unpack_impl(N128))

    def arm128(M, N, K, cfg):
        launch = mod._build_gemm(M, N, K, *cfg)

        def go(a, b, out, **kw):
            launch(mod.flyc.from_torch_tensor(a, assumed_align=16), mod.flyc.from_torch_tensor(b, assumed_align=16),
                   mod.flyc.from_torch_tensor(out, assumed_align=16),
                   stream=mod.fx.Stream(torch.cuda.current_stream(a.device)))
        return go

    def checked(task, case, arms):
        good = {}
        for label, fn in arms.items():
            snr = kb.accuracy(task, fn, case)["out"]["snr_db"]
            if snr >= SNR_DB:
                good[label] = fn
            else:
                notes.append(f"{task.name} {case} {label}: SNR {snr:.1f} dB, not timed")
        return good

    # ---- N=128 K=6144 builder knobs (389, 393, 405) ----
    n, k = 128, 6144
    plan = {
        256: [(_with(KEPT128[256], STAGES=3, UNROLL=True), 393, "kept"),
              (_with(KEPT128[256], UNROLL=True), 393, "tie"),
              (_with(KEPT128[256], KW=12), 405, "kept"),
              (_with(KEPT128[256], KW=4), 405, None)],
        512: [(_with(KEPT128[512], KW=4, STAGES=4), 405, "kept")],
        1024: [(_pro(KEPT128[1024], 63 & ~8), 409, "kept")],
        2048: [(_pro(KEPT128[2048], 15 & ~8), 409, "kept"),
               (_with(KEPT128[2048], BK=64), 389, "kept"),
               (_with(KEPT128[2048], BK=64, STAGES=5), 389, "kept"),
               (_with(KEPT128[2048], BK=256, KW=2, STAGES=2), 389, "kept")],
    }
    for m, alts in plan.items():
        task = kb.Task(kb.schema_text(N128, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        kept = "kept " + _text(KEPT128[m])
        arms = {kept: arm128(m, n, k, KEPT128[m])}
        if m == 256:
            arms[kept + " (again)"] = arms[kept]
        for cfg, _, _ in alts:
            arms[_text(cfg)] = arm128(m, n, k, cfg)
        times = kb.time_kernels(task, case, checked(task, case, arms))
        place = {"op": "gemm", "n": n, "k": k, "m": m, "builder": "n128_k6144 _build_gemm private-ring"}
        if m == 256:
            points.append(kb.point(place, times[kept], times[kept + " (again)"], labels=(kept, kept + " (again)"),
                                   control=True, line=393))
        for cfg, line, favoured in alts:
            label = _text(cfg)
            if label in times:
                points.append(kb.point(place, times[kept], times[label], labels=(kept, label),
                                       claim={"kept": "a", "tie": "tie", None: None}[favoured], original=True,
                                       line=line))

    # ---- delivered kernels against torch.matmul and aiter (376) ----
    claimed = {(64, 256): 29.26, (64, 4096): 29.53, (128, 256): 54.70, (128, 2048): 8.04,
               (256, 256): 20.34, (256, 1024): 1.51}
    for (n, m), gain in claimed.items():
        path, k = {64: (N64, 4096), 128: (N128, 6144), 256: (N256, 6144)}[n]
        task = kb.Task(kb.schema_text(path, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        delivered = kb.load_impl(path).run
        call = task.kernel_call(case)
        delivered(**call); first = call["out"].clone()
        delivered(**call); torch.cuda.synchronize()
        points.append(kb.value({"op": "gemm", "n": n, "k": k, "m": m}, [float(torch.equal(first, call["out"]))],
                               what="delivered output bitwise equal on a repeat (1 = yes)", unit="bool",
                               claimed=1.0, tolerance_pct=0.0, original=True, line=376))
        label = {64: "delivered N=64 kernel: per-wave K split, private rings" + (
                     ", here its split-K fold path" if m == 4096 else ""),
                 128: "delivered N=128 kernel: per-wave K split, private rings",
                 256: "delivered N=256 kernel: per-wave K (interleaved) + K split over workgroups"}[n]
        times = kb.time_kernels(task, case, checked(task, case, {label: delivered, "torch.matmul": torch_mm}),
                                baseline=True)
        place = {"op": "gemm", "n": n, "k": k, "m": m}
        points.append(kb.point(place, times[label], times["torch.matmul"], labels=(label, "torch.matmul"),
                               claim="a", original=True, line=376, claimed_gain_pct=gain))
        points.append(kb.point(place, times[label], times["baseline"], labels=(label, "aiter baseline"),
                               original=True, line=376))
    return {"points": points, "finding": "N=128 builder knobs; delivered vs torch.matmul and aiter; " + "; ".join(notes)}
