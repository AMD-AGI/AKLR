"""moe/grouped_workflow.md, section 7 "Usually dead", line 167 (evidence E12):

"One launch per group instead of one grouped launch. With the same kernel, per-group launches were not faster
(field, E12): about even when each group filled whole dispatch rounds, 42% slower with skewed groups. Per-group
calls of a faster dense library kernel can still beat a slower grouped kernel, a gain from the kernel, not the
launch split. The grouped launch's gap to dense was put down to L2 contention between concurrent groups ..."

E12: bf16 M-split grouped NT, N=4096, K=7168, Triton 3.8.0, one binary: G launches vs one grouped launch -0.1% to
+1.2% at 4096-8192 rows per group, +42% with 8 skewed groups (51 down to 2 blocks of 256 rows); per-group torch.mm
(hipBLASLt) -14% to -19% against the grouped launch; one torch.mm -14% to -22% against the same Triton kernel as one
dense GEMM.

Arms (all on the same tensors, one config = one binary for every Triton arm):
  grouped    aiter's persistent Triton gmm (256x256x64 tile, 256 programs, NT) in one launch over G experts
  per-group  the same gmm kernel and config launched once per group (G=1 each, its own rows and expert)
  hipblaslt  torch.mm per group (hipBLASLt), writing into the same output slices
  blas_dense one torch.mm over all rows with one weight
  dense      the same Triton gmm as one dense GEMM (G=1, one weight, all rows): the grouped launch's gap to dense
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_workflow__07_7_usually_dead", "page": "moe/grouped_workflow.md", "statements": [167]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
CONFIG = {"BLOCK_SIZE_M": 256, "BLOCK_SIZE_K": 64, "BLOCK_SIZE_N": 256, "GROUP_SIZE": 4, "GRID_DIM": 256,
          "num_warps": 8, "num_stages": 2, "waves_per_eu": 0, "matrix_instr_nonkdim": 16}
SKEW = [b * 256 for b in (51, 32, 20, 13, 8, 5, 3, 2)]
# (name, rows per group, N, K, original?, extra arms)
PLACES = [
    ("equal, 16 m-tiles a group (1 full round each)", [4096] * 8, 4096, 7168, True, ("hipblaslt", "dense", "blas_dense")),
    ("equal, 32 m-tiles a group (2 full rounds each)", [8192] * 8, 4096, 7168, True, ()),
    ("equal, 64 m-tiles a group (4 full rounds each)", [16384] * 4, 4096, 7168, False, ()),
    ("skewed 51..2 blocks of 256 rows", SKEW, 4096, 7168, True, ("hipblaslt",)),
    ("equal, 17 m-tiles a group (1 round + 16-tile tail)", [4352] * 8, 4096, 7168, False, ()),
    ("equal, 4 m-tiles a group (1/4 round each)", [1024] * 8, 4096, 7168, False, ("hipblaslt",)),
    ("MoE-like, 32 experts x 1 m-tile (1/16 round each)", [256] * 32, 4096, 7168, False, ("hipblaslt",)),
    ("equal, 16 m-tiles a group, short K", [4096] * 8, 4096, 1024, False, ()),
]


def _arms(rows, n, k):
    import torch
    from aiter.ops.triton.gemm.grouped.gmm import gmm

    g, m = len(rows), sum(rows)
    gen = torch.Generator(device="cuda").manual_seed(0)
    w = torch.randn(g, n, k, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.05   # (G, N, K): NT
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=gen)
    sizes = torch.tensor(rows, device="cuda", dtype=torch.int32)
    starts = [sum(rows[:i]) for i in range(g)]
    one = [torch.tensor([r], device="cuda", dtype=torch.int32) for r in rows]
    outs = {name: torch.empty(m, n, device="cuda", dtype=torch.bfloat16) for name in ("grouped", "per", "blas", "dense", "blas_dense")}
    rhs = w.transpose(1, 2)

    def grouped():
        gmm(a, rhs, sizes, existing_out=outs["grouped"], config=CONFIG)

    def per_group():
        for i in range(g):
            gmm(a[starts[i]:starts[i] + rows[i]], rhs[i:i + 1], one[i],
                existing_out=outs["per"][starts[i]:starts[i] + rows[i]], config=CONFIG)

    def blas():
        for i in range(g):
            torch.mm(a[starts[i]:starts[i] + rows[i]], w[i].t(), out=outs["blas"][starts[i]:starts[i] + rows[i]])

    all_rows = torch.tensor([m], device="cuda", dtype=torch.int32)

    def blas_dense():
        torch.mm(a, w[0].t(), out=outs["blas_dense"])

    def dense():
        gmm(a, rhs[0:1], all_rows, existing_out=outs["dense"], config=CONFIG)

    # accuracy: every arm against torch's per-group product in fp32
    for fn in (grouped, per_group, blas, dense, blas_dense):
        fn()
    torch.cuda.synchronize()
    snr = {}
    for name in ("grouped", "per", "blas"):
        err = sig = 0.0
        for i in range(g):
            s, e = starts[i], starts[i] + rows[i]
            ref = a[s:e].float() @ w[i].float().t()
            err += float(((outs[name][s:e].float() - ref) ** 2).sum()); sig += float((ref ** 2).sum())
        snr[name] = 10 * __import__("math").log10(sig / max(err, 1e-30))
    ref = a.float() @ w[0].float().t()
    snr["dense"] = 10 * __import__("math").log10(float((ref ** 2).sum()) / float(((outs["dense"].float() - ref) ** 2).sum()))
    snr["blas_dense"] = 10 * __import__("math").log10(float((ref ** 2).sum()) / float(((outs["blas_dense"].float() - ref) ** 2).sum()))
    del ref
    return {"grouped": grouped, "per_group": per_group, "hipblaslt": blas, "dense": dense, "blas_dense": blas_dense}, snr, (w, a, outs)


def run():
    import torch
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 64}]))
    points, notes = [], []
    for index, (name, rows, n, k, original, extra) in enumerate(PLACES):
        arms, snr, keep = _arms(rows, n, k)
        bad = {arm: v for arm, v in snr.items() if v < 40.0}
        notes.append(f"{name}: SNR dB " + ", ".join(f"{arm} {v:.1f}" for arm, v in snr.items()))
        if bad:
            raise RuntimeError(f"{name}: an arm is wrong (SNR under 40 dB): {bad}")
        chosen = {"grouped": arms["grouped"], "per-group": arms["per_group"]}
        if index == 0:
            chosen["grouped (again)"] = arms["grouped"]
        for arm in extra:
            chosen[arm] = arms[arm]
        times = kb.time_arms(task, chosen, rounds=16)
        place = {"op": "grouped_gemm_nt", "dtype": "bf16", "groups": len(rows), "rows": "+".join(
            str(r) for r in rows) if len(set(rows)) > 1 else f"{len(rows)}x{rows[0]}", "n": n, "k": k,
            "m_tiles_per_group": "/".join(str(-(-r // 256)) for r in rows) if len(set(rows)) > 1 else -(-rows[0] // 256),
            "layout": name}
        # the statement: per-group launches of the same kernel are not faster (grouped wins or ties)
        expect = "tie" if original and len(set(rows)) == 1 else "a"
        points.append(kb.point(place, times["grouped"], times["per-group"],
                               labels=("one grouped launch, persistent gmm 256x256", "one launch per group, same gmm binary"),
                               claim=expect, original=original, line=167))
        if "grouped (again)" in times:
            points.append(kb.point(place, times["grouped"], times["grouped (again)"],
                                   labels=("one grouped launch", "one grouped launch (same arm)"),
                                   control=True, line=167))
        if "hipblaslt" in times:
            points.append(kb.point(place, times["hipblaslt"], times["grouped"],
                                   labels=("torch.mm (hipBLASLt) per group", "one grouped launch, persistent gmm 256x256"),
                                   claim="a" if original else None, original=original, line=167))
        if "dense" in times:
            points.append(kb.point(place, times["dense"], times["grouped"],
                                   labels=("same gmm as one dense GEMM (1 weight)", "one grouped launch over 8 weights"),
                                   claim="a", original=original, line=167))
        if "blas_dense" in times:
            points.append(kb.point(place, times["blas_dense"], times["dense"],
                                   labels=("one torch.mm (hipBLASLt) dense", "same gmm as one dense GEMM (1 weight)"),
                                   claim="a", original=original, line=167))
        del arms, keep
        torch.cuda.empty_cache()
    return {"points": points, "notes": notes,
            "finding": "one grouped launch against per-group launches of the same Triton gmm binary, and against "
                       "per-group hipBLASLt, across round-filling, tail, small-group and skewed layouts"}
