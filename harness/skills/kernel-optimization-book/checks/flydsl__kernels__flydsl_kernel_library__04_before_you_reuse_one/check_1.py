"""flydsl/kernels/flydsl_kernel_library.md, section "Before you reuse one" (no evidence ids cited).

line 97:  "It is dispatched only through a tuned row. A shape without one never runs FlyDSL (step 4 above)."
line 100: "Persistent buffers are an aiter choice. Both split-K schemes keep their counters (and the preshuffle family
          its workspace) alive across calls in an `lru_cache`. A kernel that allocates scratch per call, or once per
          shape in its compile function and rewritten whole before it is read, must have its counters zeroed on every
          call, or compared against a value only that call writes, such as the per-dispatch tag of the N 1536 x K 7168
          kernel below."

What is measured:
- 97: aiter.tuned_gemm.gemm_a16w16 is called at bf16 shapes with and without a tuned row (exact M, M reached only
  through get_padded_m, and (N, K) with no row at all); a spy on solMap['flydsl'] counts FlyDSL dispatches.
- 100: (a) aiter's two split-K buffer builders are called twice: same object or not (persistent across calls), and
  whether the HGEMM semaphore words are left nonzero (monotonic tickets) or zeroed after a launch.
  (b) the delivered N 1536 x K 7168 kernel (per-call torch.empty scratch, dispatch-id tags) and a copy of it whose
  tag is a constant (constant_tag/, dispatch.id replaced by 7) are called with two alternating A inputs, eagerly and
  as CUDA-graph replays; outputs that miss the reference (SNR < 30 dB) are counted.
- control: the delivered kernel against itself on kbcheck's ruler at m=16.
"""
import os
import sys
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__kernels__flydsl_kernel_library__04_before_you_reuse_one",
        "page": "flydsl/kernels/flydsl_kernel_library.md", "statements": [97, 100]}

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1536_k7168/1f9d05af759316ec.json"
REPEATS = 40


def _dispatch_points():
    import torch
    import aiter.tuned_gemm as tg
    from aiter.ops.gemm_op_common import get_padded_m

    cfg = tg.get_GEMM_A16W16_config_()
    gfx = tg.get_gfx_runtime()
    cu = tg.get_cu_num()
    bf = str(torch.bfloat16)

    def row(m, n, k):
        return cfg.get((gfx, cu, m, n, k, False, bf, bf, False, False))

    fly_nk = sorted({(key[3], key[4]) for key, v in cfg.items()
                     if isinstance(key, tuple) and len(key) >= 10 and key[0] == gfx and key[1] == cu
                     and key[6] == bf and key[7] == bf and not key[5] and not key[8] and not key[9]
                     and v.get("libtype") == "flydsl"})
    calls = {"n": 0}
    orig = tg.solMap["flydsl"]

    def spy(*a, **k):
        calls["n"] += 1
        return orig(*a, **k)

    tg.solMap["flydsl"] = spy
    groups = {"exact_row": [], "padded_row_only": [], "no_row": []}
    try:
        for n, k in fly_nk[:12]:
            ms = sorted({key[2] for key in cfg if isinstance(key, tuple) and len(key) >= 10 and key[3] == n
                         and key[4] == k and key[0] == gfx and key[6] == bf and key[7] == bf
                         and cfg[key].get("libtype") == "flydsl"})
            for m in ms[:2]:
                groups["exact_row"].append((m, n, k))
            for m in range(1, 9000, 37):
                if row(m, n, k) is None and any(row(get_padded_m(m, n, k, gl), n, k) for gl in (0, 1)):
                    if row(get_padded_m(m, n, k, 0), n, k) or row(get_padded_m(m, n, k, 1), n, k):
                        groups["padded_row_only"].append((m, n, k))
                        break
            for m in (3, 777):
                if all(row(x, n, k) is None for x in (m, get_padded_m(m, n, k, 0), get_padded_m(m, n, k, 1))):
                    groups["no_row"].append((m, n, k))
        for n, k in ((1000, 7000), (1536, 7000), (5000, 2048)):   # (N, K) with no row at any M
            for m in (1, 64, 1024):
                groups["no_row"].append((m, n, k))
        out = {}
        with kb.card():
            for g, shapes in groups.items():
                hits, libs = 0, {}
                for m, n, k in shapes:
                    a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
                    b = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
                    before = calls["n"]
                    tg.gemm_a16w16(a, b)
                    torch.cuda.synchronize()
                    hit = calls["n"] > before
                    hits += hit
                    lib = tg.get_GEMM_A16W16_config(m, n, k, False, bf, bf)["libtype"]
                    libs[lib] = libs.get(lib, 0) + 1
                out[g] = (hits, len(shapes), libs, shapes[:6])
    finally:
        tg.solMap["flydsl"] = orig
    points = []
    claimed = {"exact_row": None, "padded_row_only": None, "no_row": 0}
    for g, (hits, total, libs, sample) in out.items():
        points.append(kb.value({"op": "gemm", "lookup": g, "dtype": "bf16"}, [float(hits)],
                               what=f"FlyDSL dispatches of {total} gemm_a16w16 calls; lookup libtypes {libs}; "
                                    f"shapes (m,n,k) e.g. {sample}",
                               claimed=None, unit="count", statement_says=("0" if g == "no_row" else "-"), line=97, original=(g == "no_row")))
    return points


def _buffer_points():
    import torch
    from aiter.ops.flydsl import gemm_kernels as gk
    from aiter.ops.flydsl.kernels import gemm_a16w16_gfx950 as hg

    dev = torch.device("cuda", torch.cuda.current_device())
    st = torch.cuda.current_stream()
    points = []
    with kb.card():
        s1 = hg.get_split_k_buffers(st, dev, 2)
        s2 = hg.get_split_k_buffers(st, dev, 2)
        p1 = gk._get_preshuffle_split_buffers(dev, st)
        p2 = gk._get_preshuffle_split_buffers(dev, st)
        same = float(s1[0] is s2[0] and s1[1] is s2[1]) + float(p1[0] is p2[0] and p1[1] is p2[1])
        # one aiter HGEMM split-K 2 launch at a shape it accepts, then read the semaphore words
        m, n, k = 32, 1024, 4096
        a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        b = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
        nonzero_before = int((s1[0] != 0).sum())
        err = None
        try:
            for _ in range(3):
                c = gk.flydsl_hgemm(a, b, block_m=32, block_n=64, block_k=64, stages=2, split_k=2,
                                    m_waves=1, n_waves=2, policy="ft")
            torch.cuda.synchronize()
            ref = (a.float() @ b.float().t())
            ok = float(((c.float() - ref).norm() / ref.norm()) < 1e-2)
        except Exception as e:   # the shape is refused: say so in the point
            err, ok = repr(e)[:200], float("nan")
        nonzero_after = int((s1[0] != 0).sum())
    points.append(kb.value({"op": "gemm", "what": "aiter split-K buffer builders, 2 calls each"}, [same],
                           what="builders returning the same buffers on the second call (of 2: HGEMM, preshuffle)",
                           claimed=None, unit="count", line=100, original=True, statement_says="2 (persistent)",
                           builders="HGEMM get_split_k_buffers: capture_scoped_cache; preshuffle workspace: "
                                    "functools.cache, semaphore: capture_scoped_cache (no lru_cache on this stack)"))
    points.append(kb.value({"op": "gemm", "what": "aiter HGEMM split-K 2 semaphore after 3 launches",
                            "m": m, "n": n, "k": k}, [float(nonzero_after)],
                           what=f"int64 semaphore words left nonzero (before: {nonzero_before}; result ok={ok}; "
                                f"error={err})", unit="count", line=100))
    return points


def _tag_points():
    import torch
    good = kb.load_impl(TEMPLATE)
    bad = kb.load_dir(os.path.join(HERE, "constant_tag"))
    points = []
    with kb.card():
        for m in (1, 16, 120, 384):
            n, k = 1536, 7168
            g = torch.Generator(device="cuda").manual_seed(m)
            b = torch.randn(n, k, dtype=torch.bfloat16, device="cuda", generator=g) / 32
            As = [torch.randn(m, k, dtype=torch.bfloat16, device="cuda", generator=g) for _ in range(2)]
            refs = [(x.float() @ b.float().t()) for x in As]

            def snr(out, ref):
                d = (out.float() - ref).pow(2).sum()
                return float(10 * torch.log10(ref.pow(2).sum() / d.clamp_min(1e-30)))

            for label, kern in (("dispatch-id tag, per-call scratch (delivered)", good),
                                ("constant tag, per-call scratch", bad)):
                eager_bad, worst = 0, 99.0
                outs = []
                for i in range(REPEATS):
                    out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
                    kern.run(a=As[i % 2], b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=out)
                    outs.append(out)
                torch.cuda.synchronize()
                for i, out in enumerate(outs):
                    s = snr(out, refs[i % 2])
                    worst = min(worst, s)
                    eager_bad += s < 30
                # CUDA graph: fixed scratch address across replays, A swapped between replays
                abuf = As[0].clone()
                out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
                kern.run(a=abuf, b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=out)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    kern.run(a=abuf, b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=out)
                graph_bad = 0
                for i in range(REPEATS):
                    abuf.copy_(As[i % 2])
                    graph.replay()
                    torch.cuda.synchronize()
                    s = snr(out, refs[i % 2])
                    worst = min(worst, s)
                    graph_bad += s < 30
                points.append(kb.value({"op": "gemm", "n": n, "k": k, "m": m, "arm": label},
                                       [float(eager_bad + graph_bad)],
                                       what=f"wrong outputs (SNR<30 dB) of {2 * REPEATS} calls, A alternating "
                                            f"({REPEATS} eager: {eager_bad} wrong, {REPEATS} graph replays: "
                                            f"{graph_bad} wrong); worst SNR {worst:.1f} dB",
                                       claimed=None, unit="count", line=100, statement_says=("0" if "delivered" in label else ">0 (must not reuse stale tags)"),
                                       original="delivered" in label))
    return points, good


def run():
    points = []
    points += _dispatch_points()
    points += _buffer_points()
    tp, good = _tag_points()
    points += tp
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1536, "k": 7168}, workloads=[{"m": 16}]))
    case = task.cases[0]
    print(case, kb.accuracy(task, good.run, case))
    t = kb.time_kernels(task, case, {"delivered": good.run, "delivered again": good.run})
    points.append(kb.point({"op": "gemm", "n": 1536, "k": 7168, "m": 16}, t["delivered"], t["delivered again"],
                           labels=("delivered N1536 kernel", "same kernel, second label"), control=True, line=100))
    return {"points": points,
            "finding": "FlyDSL dispatch counts per lookup class, aiter buffer persistence, and wrong-output counts "
                       "of the dispatch-tagged kernel against a constant-tag copy under alternating inputs"}


if __name__ == "__main__":
    import json
    for q in run()["points"]:
        print(q.get("place"), q.get("what"), q.get("median"), q.get("ratio"))
