"""moe/grouped_lowprec.md, section 5, line 134 (evidence E31):

"**Quantize all expert weights in one launch.** Batch the dense quantizer over `[G, N, K]` with a per-batch scale
byte base, dword-aligned so neighbouring experts' packed scales do not share a dword. *(field, E31)* 1.3-1.54x
faster than the HIP kernel; a Python loop over experts was 2.7-4.3x slower than HIP."

E31's kernels (Primus-Turbo's batched FlyDSL MXFP8 weight quantizer and the HIP kernel it was compared with) are not
on this machine. What is measured here is the general relation the instruction rests on: one launch over all G
experts' weights against a Python loop of G launches, one per expert, on this ruler (kernel time of the call in a
CUDA graph, cache flushed). The quantizer is the delivered HIP MXFP8 1x32 quantizer
(per_group_quant_mxfp8, GEAK), which is flat over elements, so [G, N, K] is one launch over G*N rows. Arms:

  * "one launch over G*N rows"               the delivered kernel on the whole [G*N, K]
  * "loop of G launches, into slices"        the same kernel, G calls on each expert's rows / scale rows
  * "loop of G aiter calls + torch.cat"      aiter's per_1x32_mx_quant_hip per expert (it allocates), then cat
                                             (the shape of a Python loop over experts as usually written)

Axes: G (launch count), per-expert size N*K (how long one launch runs against its fixed cost), K (schema axis).
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_lowprec__05_5_quantization_a_large_share_of_the_time",
        "page": "moe/grouped_lowprec.md", "statements": [134]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/quant/impls/hip/per_group_quant_mxfp8_hidden_size7168/8480caae0c25689c.json"

# (G experts, N rows per expert, K); n_tokens = G * N
PLACES = [
    (8, 4096, 7168),    # few large experts: ~0.24 G elements, launch cost small against the kernel
    (64, 384, 7168),    # many mid experts (n_tokens must differ from the place above)
    (128, 256, 2048),   # many small experts (0.5 M elements each)
    (8, 512, 2048),     # few small experts: whole tensor 8 M elements
    (4, 2048, 4096),    # few mid experts
    (32, 1536, 2048),   # mid count, mid size
]


def run():
    import torch
    from aiter import dtypes
    from aiter.ops.quant import per_1x32_mx_quant_hip

    points = []
    delivered = kb.load_impl(TEMPLATE)
    by_k = {}
    for g, n, k in PLACES:
        by_k.setdefault(k, []).append((g, n))
    for k, items in by_k.items():
        rows_to_g = {g * n: (g, n) for g, n in items}
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"hidden_size": k},
                                      workloads=[{"n_tokens": r} for r in rows_to_g]))
        for case in task.cases:
            rows = int(kb._case_axes(case)["n_tokens"])
            g, n = rows_to_g[rows]

            def one(x, quantized, scales):
                delivered.run(x=x, quantized=quantized, scales=scales)

            def loop(x, quantized, scales, g=g, n=n):
                for e in range(g):
                    sl = slice(e * n, (e + 1) * n)
                    delivered.run(x=x[sl], quantized=quantized[sl], scales=scales[sl])

            def loop_cat(x, quantized, scales, g=g, n=n):
                qs, ss = [], []
                for e in range(g):
                    q, s = per_1x32_mx_quant_hip(x[e * n:(e + 1) * n], quant_dtype=torch.float8_e4m3fn,
                                                 scale_type=dtypes.fp8_e8m0, shuffle=False)
                    qs.append(q); ss.append(s.view(torch.uint8))
                torch.cat(qs, out=quantized)
                torch.cat(ss, out=scales)

            arms = {"one": one, "loop": loop, "loop_cat": loop_cat}
            for label, fn in arms.items():
                acc = kb.accuracy(task, fn, case)
                for name, r in acc.items():  # the contract asks for bitwise outputs: hold every arm to that
                    if "error" in r or r["max_abs_diff"] != 0:
                        raise RuntimeError(f"{case} {label} {name} not bitwise equal to the baseline: {r}")
            call = task.kernel_call(case)
            times = kb.time_arms(task, {label: (lambda fn=fn: fn(**call)) for label, fn in arms.items()}
                                 | {"one_again": lambda: one(**call)})
            times = {label: kb._at_case(v, case) for label, v in times.items()}
            place = {"op": "quant_mxfp8_expert_weights", "hidden_size": k, "n_tokens": rows, "experts": g,
                     "rows_per_expert": n}
            points.append(kb.point(place, times["one"], times["loop"], line=134, claim="a",
                                   labels=("one launch over G*N rows", "loop of G launches, into slices")))
            points.append(kb.point(place, times["one"], times["loop_cat"], line=134, claim="a",
                                   labels=("one launch over G*N rows", "loop of G aiter calls + torch.cat")))
            if (g, n, k) == PLACES[0]:
                points.append(kb.point(place, times["one"], times["one_again"], line=134, control=True,
                                       labels=("one launch over G*N rows", "one launch over G*N rows (again)")))
    return {"points": points,
            "finding": "one launch over all experts against G launches of the same kernel, on the graph ruler"}
