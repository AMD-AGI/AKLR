"""gemm/small_m.md § 4. Split-K, lines 207 and 213 (correctness of aiter's split-K, no timing).

207: "The current split-K is not bitwise reproducible at split-K >= 3, or at split-K 2 with a bias: partials are
added into C in arrival order. Split-K 2 without a bias is not safe on every kernel: aiter's small-M kernel with B
loaded straight to VGPRs (m=8, N=2560, K=1536) sometimes lost a whole partial at every split-K >= 2 (E145)."
213: "bf16 partials exceeded a 0.02 relative-error gate at split-K ~ 12 (0.0241); f32 partials read 0 (E50)."

Kernel: aiter's FlyDSL A16W16 'ft' kernel (aiter/ops/flydsl/kernels/gemm_a16w16_gfx950.py), split_k > 1 adds each
split's partial into C with atomics after the first split zeroes it (or writes the bias). Its fp32-output mode adds
fp32 partials into an fp32 C (the 'f32 partials' arm, cast to bf16 after).
207: N_REP calls on the same inputs, each compared bitwise with the first, half of them while a 4096^3 bf16 matmul
runs on another stream; the count of calls that differ, and the count of calls off by more than 4 bf16 ulps of the
output's largest value (a lost partial, not a reordering).
213: aiter's tuner gate: err_ratio = share of outputs not torch.isclose(rtol=atol=1e-2) to an fp32 reference.
"""
import os
import sys

sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb

META = {"order": "gemm__small_m__04_4_split_k", "page": "gemm/small_m.md", "statements": [207, 213]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
N_REP = 200


def _hg(a, b, s, tile, bias=None, out_dtype=None):
    from aiter.ops.flydsl.gemm_kernels import flydsl_hgemm
    bm, bn, bk, mw, nw = tile
    return flydsl_hgemm(a, b, bias=bias, block_m=bm, block_n=bn, block_k=bk, stages=2, split_k=s,
                        m_waves=mw, n_waves=nw, policy="ft", out_dtype=out_dtype)


def _inputs(n, k, m):
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
    call = task.kernel_call(task.cases[0])
    return call["a"], call["b"]


def repro(points):
    import torch
    kb.take_gpu()
    side = torch.cuda.Stream()
    big = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    for (m, n, k, tile) in ((32, 1024, 3072, (32, 64, 64, 2, 2)), (1, 1024, 3072, (16, 32, 64, 1, 2)),
                            (8, 2560, 1536, (16, 32, 64, 1, 2))):
        a, b = _inputs(n, k, m)
        bias_t = torch.randn(n, device="cuda", dtype=torch.bfloat16)
        for s in (1, 2, 3, 4, 8):
            if k % (s * tile[2]):
                continue
            for bias in (None, bias_t):
                first = _hg(a, b, s, tile, bias).clone()
                ulp = 4 * float(first.abs().max().float()) * 2 ** -7
                differ = lost = 0
                for r in range(N_REP):
                    if r % 2:
                        with torch.cuda.stream(side):
                            big @ big
                    out = _hg(a, b, s, tile, bias)
                    torch.cuda.synchronize()
                    d = (out.float() - first.float()).abs().max().item()
                    differ += d > 0
                    lost += d > ulp
                place = {"op": "gemm", "n": n, "k": k, "m": m, "split_k": s, "bias": bias is not None,
                         "kernel": "aiter ft %dx%d" % tile[:2]}
                # kbcheck's verdict cannot print a claimed 0: the statement's 0 is named in 'what' instead
                says = "0" if (s == 1 or (s == 2 and bias is None)) else "most"
                points.append(kb.value(place, [float(differ)], what=f"calls of {N_REP} differing bitwise from the "
                                       f"first (statement: {says})", claimed=float(N_REP) if says == "most" else None, unit="calls", line=207,
                                       original=(m, n, k) in ((32, 1024, 3072), (1, 1024, 3072))))
                points.append(kb.value(place, [float(lost)], what=f"calls of {N_REP} off by > 4 bf16 ulp of max "
                                       "|out| (a lost partial)", claimed=None, unit="calls", line=207,
                                       original=(m, n, k) == (8, 2560, 1536)))


def gate(points):
    import torch
    kb.take_gpu()
    for (m, n, k, tile) in ((1, 32, 6144, (16, 32, 64, 1, 2)), (16, 2048, 7168, (16, 32, 64, 1, 2)),
                            (64, 1024, 7168, (64, 32, 64, 2, 2))):
        a, b = _inputs(n, k, m)
        ref = (a.float() @ b.float().t())
        for s in (1, 4, 8, 12, 16):
            if k % (s * tile[2]):
                continue
            for label, od in (("bf16 partials", None), ("f32 partials", torch.float32)):
                if s == 1 and od is not None:
                    continue
                out = _hg(a, b, s, tile, out_dtype=od).to(torch.bfloat16).float()
                ratio = 1.0 - torch.isclose(out, ref.to(torch.bfloat16).float(), rtol=1e-2, atol=1e-2).float().mean().item()
                place = {"op": "gemm", "n": n, "k": k, "m": m, "split_k": s, "partials": label}
                claimed = 0.0241 if (s == 12 and od is None) else None
                says = " (statement: 0)" if od is not None else (" (statement: > 0.02 gate)" if s >= 12 else "")
                points.append(kb.value(place, [ratio], what="err_ratio (share not isclose rtol=atol=1e-2 to fp32 "
                                       "reference)" + says, claimed=claimed, unit="ratio", line=213,
                                       original=(m, n, k) == (1, 32, 6144)))


def run():
    points = []
    repro(points)
    gate(points)
    return {"points": points, "finding": "bitwise repeatability and err_ratio of aiter's split-K by split count"}


if __name__ == "__main__":
    for p in run()["points"]:
        print(p["line"], p["place"], p["what"][:40], p["median"], p["claimed"])
