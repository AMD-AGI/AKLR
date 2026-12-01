"""gemm/mainloop.md §11 "Narrow N at M 256-4096: K over waves, each with a private LDS ring", on the N=64 K=4096
delivered kernel's builder `_build_gemm(M, N, K, PBM, PBN, BK, KW, STAGES, ROT_Y)` (private LDS ring per wave,
no barrier in the K loop, wave-order fold), each arm differing from the kept configuration in one knob:

  line 376 (E26): "The port gives each workgroup one tile and splits K over its KW waves" -- isolated here as
           the kept KW against KW=1 (same tile, one wave streams the whole K: the one-round grid).
  line 389 (E27): "BK = 128 ... At N=64 on the ported tiles it beat BK 64 at m 256-2048 ... tied at m=4096"
  line 393 (E28, E38): "Race the ring depth for each row" ... "At N=64, m=4096 ... 3 and 5 stages were 0.994% and
           0.835% slower than 4"; "N=64, BK 64 with 6-8 stages read as with 4-5"
  line 405 (E29): "More K waves than the kept count lost ... N=64, m=2048: 8 waves 8.01-8.46 against 7.24 for 4;
           N=64, m=1024: 16 waves at BK 64 5.77 against 5.37 for 8 at BK 128 ... at N=64, m 256-1024 8 waves
           tied with the port's 4"

Places: N=64 K=4096 m=256, 1024, 2048, 4096 (the evidence's); N=64 K=16384 m=256 (4x the K steps per wave);
N=256 K=6144 m=1024 (4x N, 1024 workgroups, where the N=256 kernel kept BK 64).
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__mainloop__12_11_narrow_n_at_m_256_4096_k_over_waves_e", "page": "gemm/mainloop.md",
        "statements": [376, 389, 393, 405]}

N64 = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n64_k4096/1ceb094e60e8e93a.json"
SNR_DB = 40.0  # the delivered kernel reads 47 dB against the baseline on these inputs (bf16 output rounding)


def _cfg_text(c):
    pbm, pbn, bk, kw, st, _ = c
    return f"{pbm}x{pbn} tile, BK {bk}, {kw} K waves, {st} stages"


def run():
    mod = kb.load_dir(kb.unpack_impl(N64))
    points, notes = [], []

    def arm(M, N, K, cfg):
        f = mod._build_gemm(M, N, K, *cfg)
        return lambda a, b, out, **kw: f(a, b, out)

    # (n, k, m, kept cfg, original?, [(label, cfg, line, claim: who the statement says is faster, 'a'=alt? see below)])
    # every comparison point is (statement's favoured arm = a, other arm = b) where the statement favours one
    places = [
        (64, 4096, 256, (8, 8, 128, 8, 3, 5), True, [
            ("BK 64", (8, 8, 64, 8, 3, 5), 389, "kept"),      # BK 128 beat 64 at m=256
            ("2 stages", (8, 8, 128, 8, 2, 5), 393, None),
            ("4 stages", (8, 8, 128, 8, 4, 5), 393, None),
            ("4 K waves", (8, 8, 128, 4, 3, 5), 405, "tie"),  # 8 waves tied with 4 at m 256-1024
            ("1 wave, whole K", (8, 8, 128, 1, 3, 5), 376, "kept"),
        ]),
        (64, 4096, 1024, (16, 16, 128, 8, 2, 5), True, [
            ("BK 64", (16, 16, 64, 8, 2, 5), 389, "kept"),
            ("4 K waves", (16, 16, 128, 4, 2, 5), 405, "tie"),
            ("4 K waves 4 stages", (16, 16, 128, 4, 4, 5), 393, None),
            ("16 K waves BK 64", (16, 16, 64, 16, 2, 5), 405, "kept"),
            ("1 wave, whole K", (16, 16, 128, 1, 2, 5), 376, "kept"),
        ]),
        (64, 4096, 2048, (32, 16, 64, 4, 4, 11), True, [
            ("BK 128 3 stages", (32, 16, 128, 4, 3, 11), 389, "alt"),  # BK 128 beat 64 at m=2048 (8.33 vs 8.61)
            ("3 stages", (32, 16, 64, 4, 3, 11), 393, None),
            ("6 stages", (32, 16, 64, 4, 6, 11), 393, "tie"),          # 6-8 stages read as 4-5
            ("8 K waves 2 stages", (32, 16, 64, 8, 2, 11), 405, "kept"),
            ("1 wave, whole K", (32, 16, 64, 1, 4, 11), 376, "kept"),
        ]),
        (64, 4096, 4096, (32, 16, 64, 4, 4, 11), True, [          # private ring without the fold path (E38)
            ("3 stages", (32, 16, 64, 4, 3, 11), 393, "kept"),
            ("5 stages", (32, 16, 64, 4, 5, 11), 393, "kept"),
            ("BK 128 3 stages", (32, 16, 128, 4, 3, 11), 389, "tie"),
            ("1 wave, whole K", (32, 16, 64, 1, 4, 11), 376, "kept"),
        ]),
        (64, 16384, 256, (8, 8, 128, 8, 3, 5), False, [
            ("BK 64", (8, 8, 64, 8, 3, 5), 389, "kept"),
            ("2 stages", (8, 8, 128, 8, 2, 5), 393, None),
            ("4 K waves", (8, 8, 128, 4, 3, 5), 405, None),
            ("16 K waves 2 stages", (8, 8, 128, 16, 2, 5), 405, "kept"),
            ("1 wave, whole K", (8, 8, 128, 1, 3, 5), 376, "kept"),
        ]),
        (256, 6144, 1024, (16, 16, 128, 8, 2, 5), False, [
            ("BK 64", (16, 16, 64, 8, 2, 5), 389, "kept"),
            ("4 K waves", (16, 16, 128, 4, 2, 5), 405, None),
            ("1 wave, whole K", (16, 16, 128, 1, 2, 5), 376, "kept"),
        ]),
    ]
    for n, k, m, kept, original, alts in places:
        task = kb.Task(kb.schema_text(N64, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        kept_label = "kept " + _cfg_text(kept)
        arms = {kept_label: arm(m, n, k, kept)}
        control = n == 64 and k == 4096 and m == 256
        if control:
            arms[kept_label + " (again)"] = arms[kept_label]
        for label, cfg, _, _ in alts:
            pbm, pbn, bk, kw, st, _ = cfg
            assert kw * st * (pbm + pbn) * bk * 2 <= 160 * 1024, (label, cfg)  # LDS of the private rings
            arms[label] = arm(m, n, k, cfg)
        if m == 4096:  # the delivered kernel serves m=4096 with its split-K fold kernel, not the private ring
            arms["delivered split-K fold (64-row tile, S 4)"] = kb.load_impl(N64).run
        good = {}
        for label, fn in arms.items():
            snr = kb.accuracy(task, fn, case)["out"]["snr_db"]
            if snr >= SNR_DB:
                good[label] = fn
            else:
                notes.append(f"n={n} k={k} m={m} {label}: SNR {snr:.1f} dB, not timed")
        times = kb.time_kernels(task, case, good)
        base = {"op": "gemm", "n": n, "k": k, "m": m, "builder": "n64_k4096 _build_gemm private-ring"}
        if control:
            points.append(kb.point(base, times[kept_label], times[kept_label + " (again)"],
                                   labels=(kept_label, kept_label + " (again)"), control=True, line=389))
        for label, cfg, line, favoured in alts:
            if label not in times:
                continue
            alt_label = label + " (" + _cfg_text(cfg) + ")"
            if favoured == "alt":
                points.append(kb.point(base, times[label], times[kept_label], labels=(alt_label, kept_label),
                                       claim="a", original=original, line=line))
            else:
                claim = {"kept": "a", "tie": "tie", None: None}[favoured]
                points.append(kb.point(base, times[kept_label], times[label], labels=(kept_label, alt_label),
                                       claim=claim, original=original, line=line))
        fold = "delivered split-K fold (64-row tile, S 4)"
        if fold in times:
            points.append(kb.point(base, times[fold], times[kept_label], labels=(fold, kept_label),
                                   original=original, line=393))
    return {"points": points, "finding": "per-knob arms of the N=64 private-ring builder; " + "; ".join(notes)}
