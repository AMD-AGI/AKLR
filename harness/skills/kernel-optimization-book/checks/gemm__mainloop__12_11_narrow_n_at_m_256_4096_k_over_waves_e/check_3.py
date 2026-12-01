"""gemm/mainloop.md §11, line 412 (E31): "Race, do not adopt: issuing the next tile's DMA before the wait
(`lgkmcnt(0)`, issue, `vmcnt((S - 1) · loads)`) came with BK 128 in a +9.3% round at N=256 (not timed apart), read
up to 5% slower at N=128 (m=256) and was not shown correct at N=64; giving wave w the K tiles w, w + KW, ... in
place of a contiguous slice paid 1.1% at N=256, m 512-1024 and lost at N=64 and N=128; refilling a slot as soon
as its fragments were read lost at N=128 and N=256."

Arms: the N=64 K=4096 delivered builder `_build_gemm` (copied into n64_variants/ with two flags added: ILV,
ISSUE_FIRST; with both off it is the delivered code) at its kept rows; places N=64 K=4096 m=256/1024/2048,
N=64 K=16384 m=256, N=256 K=6144 m=1024. Early slot release is not built here.

Also line 409 (E30): "Spread the fold over every thread. At N=256, all 256 threads folding 1-4 columns each in wave
order, with packed stores, in place of wave 0 folding ... +2.15%". Arms: the N=256 K=6144 delivered builder `_build`
(copied into n256_wave0_fold/ with a WAVE0_FOLD flag; off, it is the delivered code) at its m=256 row (KS 1, the
all-thread fold); places N=256 K=6144 m=256 (original), N=256 K=8192 m=256, N=128 K=6144 m=256 (XCD box 2x8).
"""
import os
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__mainloop__12_11_narrow_n_at_m_256_4096_k_over_waves_e", "page": "gemm/mainloop.md",
        "statements": [412, 409]}

N64 = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n64_k4096/1ceb094e60e8e93a.json"
HERE = os.path.dirname(os.path.abspath(__file__))
SNR_DB = 40.0  # the delivered kernel reads about 47 dB against the baseline


def run():
    import torch
    mod = kb.load_dir(os.path.join(HERE, "n64_variants"))
    points, notes = [], []

    def arm(M, N, K, cfg, **flags):
        f = mod._build_gemm(M, N, K, *cfg, **flags)
        return lambda a, b, out, **kw: f(a, b, out)

    places = [(64, 4096, 256, (8, 8, 128, 8, 3, 5), True), (64, 4096, 1024, (16, 16, 128, 8, 2, 5), True),
              (64, 4096, 2048, (32, 16, 64, 4, 4, 11), True), (64, 16384, 256, (8, 8, 128, 8, 3, 5), False),
              (256, 6144, 1024, (16, 16, 128, 4, 2, 5), False)]
    for n, k, m, cfg, original in places:
        task = kb.Task(kb.schema_text(N64, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        pbm, pbn, bk, kw, st, _ = cfg
        base = f"{pbm}x{pbn} tile, BK {bk}, {kw} K waves, {st} stages"
        kept = base + ", contiguous K slice per wave, wait then issue"
        arms = {kept: arm(m, n, k, cfg),
                base + ", K tiles interleaved over waves": arm(m, n, k, cfg, ILV=True),
                base + ", issue next DMA before the wait": arm(m, n, k, cfg, ISSUE_FIRST=True)}
        if n == 64 and k == 4096 and m == 256:
            arms[kept + " (again)"] = arms[kept]
        good = {}
        for label, fn in arms.items():
            snr = kb.accuracy(task, fn, case)["out"]["snr_db"]
            call = task.kernel_call(case)
            fn(**call); first = call["out"].clone(); fn(**call); torch.cuda.synchronize()
            same = bool(torch.equal(first, call["out"]))
            if snr >= SNR_DB and same:
                good[label] = fn
            else:
                notes.append(f"n={n} k={k} m={m} {label}: SNR {snr:.1f} dB, bitwise repeat {same}: not timed")
        times = kb.time_kernels(task, case, good)
        place = {"op": "gemm", "n": n, "k": k, "m": m, "builder": "n64_k4096 _build_gemm private-ring"}
        if kept + " (again)" in times:
            points.append(kb.point(place, times[kept], times[kept + " (again)"], labels=(kept, kept + " (again)"),
                                   control=True, line=412))
        for label, claim in ((base + ", K tiles interleaved over waves", "b" if n == 256 else "a"),
                             (base + ", issue next DMA before the wait", None)):
            if label in times:
                points.append(kb.point(place, times[kept], times[label], labels=(kept, label), claim=claim,
                                       original=original, line=412))
    mod256 = kb.load_dir(os.path.join(HERE, "n256_wave0_fold"))
    N256 = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n256_k6144/e144986609f2bd34.json"

    def arm256(M, N, K, box, wave0):
        launch = mod256._build(M, N, K, 16, 16, 128, box, 1, False, mod256._KROT[256], WAVE0_FOLD=wave0)

        def go(a, b, out, **kw):
            launch(a.data_ptr(), b.data_ptr(), out.data_ptr(), 0, torch.cuda.current_stream(a.device).cuda_stream)
        return go

    for n, k, box, original in ((256, 6144, (4, 8), True), (256, 8192, (4, 8), False), (128, 6144, (2, 8), False)):
        m = 256
        task = kb.Task(kb.schema_text(N256, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        base = "16x16 tile, BK 128, 4 K waves (interleaved), 2 stages"
        spread, wave0 = base + ", all 256 threads fold, packed stores", base + ", wave 0 folds"
        arms = {spread: arm256(m, n, k, box, False), wave0: arm256(m, n, k, box, True)}
        good = {}
        for label, fn in arms.items():
            snr = kb.accuracy(task, fn, case)["out"]["snr_db"]
            if snr >= SNR_DB:
                good[label] = fn
            else:
                notes.append(f"n={n} k={k} m={m} {label}: SNR {snr:.1f} dB, not timed")
        times = kb.time_kernels(task, case, good)
        place = {"op": "gemm", "n": n, "k": k, "m": m, "builder": "n256_k6144 _build private-ring, KS 1"}
        if len(times) == 2:
            points.append(kb.point(place, times[spread], times[wave0], labels=(spread, wave0), claim="a",
                                   original=original, line=409))
    return {"points": points, "finding": "interleaved K and issue-first on the N=64 builder; " + "; ".join(notes)}
