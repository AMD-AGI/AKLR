"""gemm/small_m.md section 7, line 447 (evidence E104):

"A row serves every M that pads to it. By the table above, a table holding only an M=96 row serves M 81-96 and
nothing else, one holding only an M=16 row every M from 1 to 16, and an M=128 row M 65-128. M=72 tries 72, 80 and
128, not 96; M=3 tries 3, 16, 4. (field, E104) An arm of four tuned rows cost the step 2.6-3.4%; the one row that
lost was a padded M=96 row, at M=84. Validate a row across every M that reaches it, and add it only if it beats
what the pad fallback already gives."

Two parts:
1. the padding walk, read from aiter's own lookup (get_padded_m / get_GEMM_A16W16_tuned_config with a one-row
   table): which M a lone row at M=96, 16, 128 serves (values: count of M served, first and last M);
2. the relation behind "validate a row across every M that reaches it": the kernel aiter's shipped table holds
   for M=96 at a shape, run at M that pad to 96 (81, 84), against the no-row fallback (torch / hipBLASLt, what
   the lookup gives when no row matches) and against the shipped exact row at that M. The fork's o_proj
   t96x96x128 split-K 4 row of E104 is not in this aiter; N=6144, K=4096 (GLM-5.2 TP4 o_proj) is its analogue.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__small_m__07_7_aiter_s_tuned_table_at_small_m", "page": "gemm/small_m.md",
        "statements": [447]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
BF16 = "torch.bfloat16"
# (n, k) and the M at which the padded-96 row is raced; B bytes 50 MB, 14 MB, 8 MB, 3 MB (one under the 4 MiB L2)
PLACES = [((6144, 4096), [81, 84, 96]), ((1024, 7168), [84, 96]), ((4096, 1024), [84, 96]), ((256, 6144), [84, 96])]
MIN_SNR_DB = 40.0


def padding_points():
    import aiter.tuned_gemm as tg
    from aiter.ops.gemm_op_common import get_padded_m

    points = []
    n, k = 6144, 4096
    for row_m in (96, 16, 128):
        served = [m for m in range(1, 257)
                  if row_m in (m, get_padded_m(m, n, k, 0), get_padded_m(m, n, k, 1))]
        claimed = {96: (81, 96), 16: (1, 16), 128: (65, 128)}[row_m]
        place = {"op": "gemm", "n": n, "k": k, "lone_row_m": row_m}
        points.append(kb.value(place, [float(min(served))], what=f"lowest M a lone M={row_m} row serves",
                               claimed=float(claimed[0]), unit="M", tolerance_pct=0.0, line=447))
        points.append(kb.value(place, [float(len(served))], what=f"number of M a lone M={row_m} row serves",
                               claimed=float(claimed[1] - claimed[0] + 1), unit="M", tolerance_pct=0.0, line=447))
    for m, claimed in ((72, (72, 80, 128)), (3, (3, 16, 4))):
        walk = (m, get_padded_m(m, n, k, 0), get_padded_m(m, n, k, 1))
        for step, (got, want) in enumerate(zip(walk, claimed)):
            points.append(kb.value({"op": "gemm", "n": n, "k": k, "m": m, "walk_step": step}, [float(got)],
                                   what=f"M tried at step {step} of the walk", claimed=float(want), unit="M",
                                   tolerance_pct=0.0, line=447))
    # the walk as the lookup does it, on a one-row table: does a lone M=96 row reach M=84 and not M=72 / 97?
    cfg = tg.get_GEMM_A16W16_config_()
    gfx, cu = tg.get_gfx_runtime(), tg.get_cu_num()
    key96 = (gfx, cu, 96, n, k, False, BF16, BF16, False, False)
    row96 = cfg.get(key96)
    saved = dict(cfg)
    try:
        cfg.clear()
        cfg[key96] = row96
        for m in (72, 80, 81, 84, 96, 97):
            hit = tg.get_GEMM_A16W16_tuned_config(m, n, k, False, BF16, BF16, gfx=gfx, cu_num=cu)
            points.append(kb.value({"op": "gemm", "n": n, "k": k, "m": m, "table": "only an M=96 row"},
                                   [1.0 if hit is not None else 0.0], what="lookup returns the M=96 row (1/0)",
                                   unit="", line=447))
    finally:
        cfg.clear()
        cfg.update(saved)
    return points


def run():
    import torch
    import aiter.tuned_gemm as tg

    points = padding_points()
    cfg = tg.get_GEMM_A16W16_config_()
    gfx, cu = tg.get_gfx_runtime(), tg.get_cu_num()

    def arm(config):
        func = tg.solMap[config["libtype"]]

        def run_(*, a, b, trans_b, bias, out_dtype, out):
            func(a, b, config["solidx"], None, torch.bfloat16, None, None, None, False, config=config, out=out)
        return run_

    fallback = {"libtype": "torch", "solidx": 0, "kernelName": "", "splitK": None}
    notes = []
    for (n, k), ms in PLACES:
        row96 = dict(cfg[(gfx, cu, 96, n, k, False, BF16, BF16, False, False)])
        name96 = f"M=96 row {row96['libtype']} {str(row96.get('kernelName'))[:60]}"
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
        for m in ms:
            case = f"m={m}"
            kernels = {"padded M=96 row": arm(row96), "no row: torch fallback": arm(fallback)}
            exact = cfg.get((gfx, cu, m, n, k, False, BF16, BF16, False, False))
            if exact is not None and m != 96:
                kernels["shipped exact row"] = arm(dict(exact))
            if (n, k, m) == (6144, 4096, 84):
                kernels["padded M=96 row (copy)"] = arm(row96)
            for label, run_ in list(kernels.items()):
                acc = kb.accuracy(task, run_, case)["out"]
                if not acc.get("snr_db", 0) >= MIN_SNR_DB:
                    notes.append(f"{n}x{k} m={m} {label} dropped: {acc}")
                    del kernels[label]
            times = kb.time_kernels(task, case, kernels)
            place = {"op": "gemm", "n": n, "k": k, "m": m, "row": name96}
            if "padded M=96 row" in times and "no row: torch fallback" in times:
                points.append(kb.point(place, times["padded M=96 row"], times["no row: torch fallback"],
                                       labels=("padded M=96 row", "no row: torch fallback"), line=447))
            if "shipped exact row" in times:
                points.append(kb.point({**place, "exact": str(exact.get("kernelName"))[:60]},
                                       times["padded M=96 row"], times["shipped exact row"],
                                       labels=("padded M=96 row", "shipped exact row"), line=447))
            if "padded M=96 row (copy)" in times:
                points.append(kb.point(place, times["padded M=96 row"], times["padded M=96 row (copy)"],
                                       labels=("padded M=96 row", "padded M=96 row (copy)"), control=True,
                                       line=447))
    return {"points": points, "notes": notes,
            "finding": "padding walk read from aiter's lookup; the shipped M=96 row raced at M padding to it "
                       "against the no-row fallback and the shipped exact row"}
