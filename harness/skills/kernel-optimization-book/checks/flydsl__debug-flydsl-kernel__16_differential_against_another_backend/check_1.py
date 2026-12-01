"""flydsl/debug-flydsl-kernel.md, section "Differential against another backend", line 233 (no evidence cited):

    torch.testing.assert_close(flydsl_output, gluon_output, atol=5e-3, rtol=5e-3)
    "An element-wise comparison against a Gluon or Triton implementation of the same math localizes the
    divergence far faster than reasoning about the layout."

"Far faster" is about the author's debugging time, which no GPU reading decides. What a measurement does decide
is whether the comparison the page prescribes, run as written, localizes a divergence: (1) how many elements a
CORRECT FlyDSL GEMM and a CORRECT Triton GEMM of the same math disagree on under atol=rtol=5e-3 (false alarms),
and (2) for a planted layout defect (two 16-column MFMA blocks swapped in one 16-row block) and a planted
accumulation defect (one 16x16 tile missing its last 32 K values), the recall and precision of the mismatch
mask and whether its bounding box is the planted block. Places: bf16 GEMM, delivered FlyDSL kernels against the
delivered Triton kernel (n=6144, k=2048) and aiter's Triton gemm_a16w16 elsewhere, along K (512..16384, the length
of the accumulation that sets how far two correct reductions drift) and m (8..1024).
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__debug-flydsl-kernel__16_differential_against_another_backend",
        "page": "flydsl/debug-flydsl-kernel.md", "statements": [233]}

G = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls"
PLACES = [  # (flydsl impl, delivered triton impl or None for aiter's gemm_a16w16, n, k, m)
    (f"{G}/flydsl/gemm_n6144_k2048/41a72a4141c9d3ef.json", f"{G}/triton/gemm_n6144_k2048/8307d207feb8e734.json", 6144, 2048, 8),
    (f"{G}/flydsl/gemm_n6144_k2048/41a72a4141c9d3ef.json", f"{G}/triton/gemm_n6144_k2048/8307d207feb8e734.json", 6144, 2048, 64),
    (f"{G}/flydsl/gemm_n28672_k512/1bb4b87c023603b1.json", None, 28672, 512, 256),
    (f"{G}/flydsl/gemm_n1536_k1536/c0a0e3f40d08058c.json", None, 1536, 1536, 64),
    (f"{G}/flydsl/gemm_n1536_k7168/033eae1b7b36c5ae.json", None, 1536, 7168, 1024),
    (f"{G}/flydsl/gemm_n6144_k16384/bcdd859c59f09017.json", None, 6144, 16384, 64),
]
TOL = dict(atol=5e-3, rtol=5e-3)


def _mask_stats(got, other, planted):
    import torch
    bad = ~torch.isclose(got.float(), other.float(), **TOL)
    hit = int((bad & planted).sum()); flagged = int(bad.sum()); n_planted = int(planted.sum())
    rows = bad.any(1).nonzero().flatten(); cols = bad.any(0).nonzero().flatten()
    box = (int(rows.min()), int(rows.max()), int(cols.min()), int(cols.max())) if flagged else None
    # the densest 16x16 tile of the mask: does the comparison point at the planted tile even with false alarms?
    mr, nc = bad.shape[0] // 16 * 16 or bad.shape[0], bad.shape[1] // 16 * 16
    th = min(16, mr)
    tiles = bad[:mr, :nc].reshape(mr // th, th, nc // 16, 16).sum((1, 3))
    i, j = divmod(int(tiles.argmax()), tiles.shape[1])
    densest_planted = bool(planted[i * th:(i + 1) * th, j * 16:(j + 1) * 16].any())
    return hit / n_planted, (hit / flagged if flagged else 0.0), box, densest_planted


def run():
    import torch
    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16
    points, notes = [], []
    control_done = False
    for fly_path, tri_path, n, k, m in PLACES:
        task = kb.Task(kb.schema_text(fly_path, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        place = {"op": "gemm", "n": n, "k": k, "m": int(kb._case_axes(case)["m"]), "dtype": "bf16"}
        fly = kb.load_impl(fly_path)
        tri = kb.load_impl(tri_path) if tri_path else None
        acc = kb.accuracy(task, fly.run, case)["out"]
        with kb.card():
            call = task.kernel_call(case)
            a, b = call["a"], call["b"]          # trans_b: b is (n, k)
            fly.run(**call); y_fly = call["out"].clone()
            if tri is not None:
                call2 = dict(call); call2["out"] = torch.empty_like(y_fly); tri.run(**call2); y_tri = call2["out"].clone()
                tri_label = "delivered Triton GEMM"
            else:
                y_tri = gemm_a16w16(a, b, dtype=torch.bfloat16); tri_label = "aiter Triton gemm_a16w16"
            ref = a.float() @ b.float().T
            # planted accumulation defect: tile rows 0..15, cols 0..15 computed without the last 32 K values
            short = (a[:16, :-32].float() @ b[:16, :-32].float().T).to(torch.bfloat16)
            torch.cuda.synchronize()
        rel = lambda y: float((y.float() - ref).norm() / ref.norm())
        false_alarms = int((~torch.isclose(y_fly.float(), y_tri.float(), **TOL)).sum())
        d = (y_fly.float() - y_tri.float()).abs()
        rtol_needed = float(((d - TOL["atol"]).clamp(min=0) / y_tri.float().abs().clamp(min=1e-6)).max())
        same_math_fail = float((~torch.isclose(y_fly.float(), y_tri.float(), **TOL)).float().mean())
        bits_equal = float((y_fly == y_tri).float().mean())
        pv = lambda what, x, unit="fraction": points.append(kb.value(place, kb._at_case([x], case), what=what,
                                                                     unit=unit, line=233, other=tri_label))
        pv("relative L2 error of the FlyDSL output against an fp32 reference", rel(y_fly))
        pv(f"relative L2 error of the {tri_label} output against an fp32 reference", rel(y_tri))
        pv("fraction of elements bitwise equal between correct FlyDSL and correct Triton outputs", bits_equal)
        pv("fraction of elements a correct FlyDSL and a correct Triton output fail assert_close(atol=rtol=5e-3) on "
           "(false alarms of the page's comparison)", same_math_fail)
        pv("elements a correct FlyDSL and a correct Triton output fail assert_close(atol=rtol=5e-3) on", false_alarms,
           "elements")
        pv("smallest rtol (atol=5e-3) at which correct FlyDSL and Triton outputs pass assert_close", rtol_needed)
        # planted layout defect: swap columns 32..47 with 48..63 in rows 0..15
        rows = min(16, y_fly.shape[0])
        bad_layout = y_fly.clone(); bad_layout[:rows, 32:48], bad_layout[:rows, 48:64] = \
            y_fly[:rows, 48:64].clone(), y_fly[:rows, 32:48].clone()
        planted = torch.zeros_like(y_fly, dtype=torch.bool); planted[:rows, 32:64] = True
        planted &= bad_layout != y_fly
        r, p, box, dense = _mask_stats(bad_layout, y_tri, planted)
        pv("recall of the mismatch mask on a planted 16-column block swap", r)
        pv("precision of the mismatch mask on a planted 16-column block swap", p)
        pv("densest 16x16 tile of the mismatch mask lies in the planted block swap (1 yes, 0 no)", float(dense), "bool")
        bad_acc = y_fly.clone(); bad_acc[:rows, :16] = short[:rows, :16]
        planted2 = torch.zeros_like(planted); planted2[:rows, :16] = True
        r2, p2, box2, dense2 = _mask_stats(bad_acc, y_tri, planted2)
        pv("recall of the mismatch mask on a planted 16x16 tile missing its last 32 K values", r2)
        pv("precision of the mismatch mask on a planted 16x16 tile missing its last 32 K values", p2)
        pv("densest 16x16 tile of the mismatch mask is the planted short-K tile (1 yes, 0 no)", float(dense2), "bool")
        notes.append(f"{case} n={n} k={k}: flydsl snr {acc['snr_db']:.1f} dB vs baseline; same-math false alarms "
                     f"{false_alarms}/{y_fly.numel()} (rtol needed {rtol_needed:.4f}, bitwise equal {bits_equal:.3f}); swap recall {r:.2f} precision {p:.2f} box {box} densest-tile-correct {dense}; short-K recall {r2:.2f} "
                     f"precision {p2:.2f} box {box2} densest-tile-correct {dense2}")
        if not control_done:
            t = kb.time_kernels(task, case, {"flydsl": fly.run, "flydsl again": fly.run})
            points.append(kb.point(place, t["flydsl"], t["flydsl again"], labels=("FlyDSL GEMM", "same FlyDSL GEMM"),
                                   control=True, line=233))
            control_done = True
    print("\n".join(notes))
    return {"points": points, "finding": " | ".join(notes)}


if __name__ == "__main__":
    print(run()["finding"])
