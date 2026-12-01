"""flydsl/kernels/flydsl_knob_space.md, section "Failure modes" (no evidence ids; both statements unmarked):

line 150: "| `ValueError: Invalid N for this kernel` | N is not a multiple of `tile_n` | pick a `tile_n` that divides N |"
line 155: "| Outputs differ between identical runs | HGEMM split-K >= 3, or split-K 2 with a bias, adds partials by
           atomics in arrival order | split-K 1, or 2 without a bias, where runs must match bitwise |"

Arms: aiter's own `flydsl_hgemm` (aiter/ops/flydsl/gemm_kernels.py, generic gfx950 a16w16 kernel, policy "ft"
unless named). Line 150: does an N that is not a multiple of block_n raise, or run and give the right answer
(max |out - fp32 ref| / max |ref| <= 1e-2, bf16 output)? Line 155: the same call on the same tensors 100 times,
the count of runs whose output is not bitwise equal to the first run's.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__kernels__flydsl_knob_space__06_failure_modes",
        "page": "flydsl/kernels/flydsl_knob_space.md", "statements": [150, 155]}

REPS = 100
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"


def _inputs(torch, M, N, K, bias):
    g = torch.Generator(device="cuda").manual_seed(1)
    a = torch.randn(M, K, dtype=torch.bfloat16, device="cuda", generator=g)
    b = torch.randn(N, K, dtype=torch.bfloat16, device="cuda", generator=g)
    bi = torch.randn(N, dtype=torch.bfloat16, device="cuda", generator=g) * 10 if bias else None
    return a, b, bi


def run():
    import torch
    from aiter.ops.flydsl.gemm_kernels import flydsl_hgemm

    points = []
    with kb.card():
        # ---- line 150: N tail ----
        for M, N, K, bm, bn, policy in [(64, 192, 1024, 64, 64, "ft"),    # N a multiple of block_n: legal
                                        (64, 200, 1024, 64, 128, "ft"),   # the page's own example: "N=200 with tile_n 128 raises"
                                        (64, 200, 1024, 64, 128, "ht"),
                                        (64, 1000, 1024, 64, 64, "ft"),
                                        (16, 1000, 7168, 16, 64, "ft"),
                                        (64, 200, 1024, 64, 128, "ft_split_k2")]:
            a, b, _ = _inputs(torch, M, N, K, False)
            kw = dict(block_m=bm, block_n=bn, block_k=64, m_waves=1 if bm < 32 else 2)
            if policy == "ft_split_k2":
                kw.update(split_k=2, policy="ft")
            else:
                kw.update(policy=policy)
            place = {"op": "gemm", "m": M, "n": N, "k": K, "block_n": bn, "policy": policy, "n_mod_block_n": N % bn}
            try:
                out = flydsl_hgemm(a, b, **kw)
                torch.cuda.synchronize()
                ref = a.float() @ b.float().t()
                rel = float((out.float() - ref).abs().max() / ref.abs().max())
                raised, err = 0.0, ""
            except Exception as error:  # noqa: BLE001
                raised, rel, err = 1.0, None, f"{type(error).__name__}: {str(error)[:160]}"
            points.append(kb.value(place, [raised], what="raises (1) or runs (0)", unit="flag", line=150,
                                   original=(N == 200 and policy == "ft"), rel_err=rel,
                                   correct=(rel is not None and rel <= 1e-2), error=err))

        # ---- line 155: bitwise run-to-run determinism of split-K ----
        shapes = [(1, 1024, 7168, 16, 64), (16, 1024, 8192, 64, 128), (64, 4096, 4096, 64, 128),
                  (256, 8192, 8192, 128, 128)]
        for M, N, K, bm, bn in shapes:
            for odt in (torch.bfloat16, torch.float32):
                if odt is torch.float32 and M == 256:
                    continue
                for sk in (1, 2, 3, 4, 8):
                    for bias in (False, True):
                        a, b, bi = _inputs(torch, M, N, K, bias)
                        kw = dict(block_m=bm, block_n=bn, block_k=64, split_k=sk, stages=2, out_dtype=odt,
                                  m_waves=1 if bm < 32 else 2)
                        first = flydsl_hgemm(a, b, bias=bi, **kw).clone()
                        ref = a.float() @ b.float().t() + (bi.float() if bias else 0)
                        rel = float((first.float() - ref).abs().max() / ref.abs().max())
                        iview = torch.int32 if odt is torch.float32 else torch.int16
                        bad, frac = 0, 0.0
                        for _ in range(REPS):
                            out = flydsl_hgemm(a, b, bias=bi, **kw)
                            diff = out.view(iview) != first.view(iview)
                            if bool(diff.any()):
                                bad += 1
                                frac = max(frac, float(diff.float().mean()))
                        torch.cuda.synchronize()
                        place = {"op": "gemm", "m": M, "n": N, "k": K, "split_k": sk, "bias": bias,
                                 "out_dtype": str(odt).split(".")[-1], "block_m": bm, "block_n": bn}
                        points.append(kb.value(place, [float(bad)], what=f"runs of {REPS} not bitwise equal to the first",
                                               unit="runs", line=155, original=False,
                                               max_frac_elems_differing=frac, rel_err=rel))

    # ---- the ruler's control (one timing place, same arm twice) ----
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 16}]))
    case = task.cases[0]
    call = task.api_call(case)
    a, b = call["a"], call["b"]
    fn = lambda: flydsl_hgemm(a, b, block_m=16, block_n=64, block_k=64, split_k=1, m_waves=1)
    times = kb.time_arms(task, {"split-K 1 (x)": fn, "split-K 1 (y)": fn})
    points.append(kb.point({"op": "gemm", "m": 16, "n": 1024, "k": 7168}, times["split-K 1 (x)"],
                           times["split-K 1 (y)"], labels=("split-K 1 (x)", "split-K 1 (y)"), control=True, line=155))
    return {"points": points,
            "finding": "N tails run correctly on this aiter; split-K 1 and 2 without bias are bitwise stable, "
                       "split-K >= 3 differs every run, split-K 2 with a bias differs at some shapes and not others"}
