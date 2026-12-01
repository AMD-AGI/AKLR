"""flydsl/kernels/flydsl_kernel_library.md, section "How the bf16 path is reached" (no evidence ids cited):

line 81: "4. Without a tuned row the default is hipBLASLt, asm, skinny, Triton or torch, never FlyDSL: **a FlyDSL GEMM
          runs only where a tuned row names it.**"
line 83: "5. `flydsl_gemm` fuses a bias only when the output dtype is the input dtype and the bias has that dtype, and
          otherwise adds it after the GEMM (`tuned_gemm.py:493-524`). The kernel's output is always the input dtype;
          a row with an fp32 `outdtype` runs the bf16 GEMM and casts the result (`tuned_gemm.py:526`)."

Both describe code. The check runs that code on this stack and records what happens:
  - line 81: aiter's lookup at shapes absent from the bf16 tuned table (bias, fp32 out, preshuffled B, small/large M)
    and the backend each one dispatches to; a counter on the flydsl backend over real gemm_a16w16 calls there.
  - line 83: flydsl_gemm called through gemm_a16w16 at tuned flydsl rows, with flydsl_hgemm wrapped to read the bias
    it is handed, the out_dtype it is asked for and the dtype it returns; for an fp32 row, the share of output
    elements that are not bf16-representable (0 if the kernel wrote bf16 and the result was cast, ~1 if the kernel
    wrote fp32 itself).
One timing control: the fp32-out flydsl row's call under two labels.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__kernels__flydsl_kernel_library__02_how_the_bf16_path_is_reached",
        "page": "flydsl/kernels/flydsl_kernel_library.md", "statements": [81, 83]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k4096/8558eb8e9b001462.json"


def _rows():
    import csv
    from aiter.jit.core import AITER_CONFIGS
    with open(AITER_CONFIGS.AITER_CONFIG_GEMM_BF16_FILE) as f:
        return list(csv.DictReader(f))


def run():
    import torch
    import aiter
    from aiter import tuned_gemm as tg
    from aiter.ops.shuffle import shuffle_weight

    points, notes = [], []
    rows = _rows()
    gfx, cu = tg.get_gfx_runtime(), tg.get_cu_num()
    tuned = {(int(r["M"]), int(r["N"]), int(r["K"]), r["bias"], r["outdtype"], r["bpreshuffle"]) for r in rows
             if r["gfx"] == gfx and int(r["cu_num"]) == cu}
    fly_rows = [r for r in rows if r["libtype"] == "flydsl" and r["gfx"] == gfx and int(r["cu_num"]) == cu]

    # ---- line 81: lookups at untuned shapes -------------------------------------------------------------------
    # a FlyDSL row's shape with one key changed (so FlyDSL would be the natural pick), plus generic shapes
    probes = []
    for r in fly_rows[::max(1, len(fly_rows) // 40)]:
        M, N, K = int(r["M"]), int(r["N"]), int(r["K"])
        for m2 in (M + 3, 3 * M + 5, 8192 + M):
            probes.append((m2, N, K, r["bias"] == "True", r["outdtype"], False))
        probes.append((M, N, K, r["bias"] != "True", r["outdtype"], False))
        probes.append((M, N + 64, K, r["bias"] == "True", r["outdtype"], False))
    for m in (1, 7, 64, 333, 4096):
        for n, k in ((1000, 3000), (4160, 5120), (128, 128)):
            for out in ("torch.bfloat16", "torch.float32"):
                probes.append((m, n, k, False, out, False))
                probes.append((m, n, k, True, out, False))
        probes.append((m, 4096, 4096, False, "torch.bfloat16", True))
    seen, libs, untuned = set(), {}, []
    for p in probes:
        key = (p[0], p[1], p[2], str(p[3]), p[4], str(p[5]))
        padded = {(tg.get_padded_m(p[0], p[1], p[2], gl), *key[1:]) for gl in (0, 1)} | {key}
        if padded & tuned or key in seen:
            continue  # only shapes whose lookup finds no row at all
        seen.add(key)
        untuned.append(p)
        cfg = tg.get_GEMM_A16W16_config(p[0], p[1], p[2], p[3], "torch.bfloat16", p[4], False, p[5], gfx, cu)
        libs[cfg["libtype"]] = libs.get(cfg["libtype"], 0) + 1
    fly_default = libs.get("flydsl", 0)
    notes.append(f"untuned lookups: {len(seen)}, backends {libs}")
    points.append(kb.value({"op": "gemm", "what": "untuned shapes", "n_shapes": len(seen)}, [float(len(seen) - fly_default)],
                           what="untuned shapes whose default config is not flydsl", claimed=float(len(seen)), unit="count",
                           tolerance_pct=0.0, line=81, backends=libs))

    # real calls at untuned shapes: count calls into the flydsl backend
    calls = {"n": 0}
    orig_fly = tg.solMap["flydsl"]

    def counting(*a, **k):
        calls["n"] += 1
        return orig_fly(*a, **k)

    tg.solMap["flydsl"] = counting
    real = 0
    try:
        for (m, n, k, bias, out, pre) in untuned[::max(1, len(untuned) // 40)]:
            if pre:
                continue
            A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            B = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
            b = torch.randn(n, dtype=torch.bfloat16, device="cuda") if bias else None
            tg.gemm_a16w16(A, B, b, otype=eval(out))
            real += 1
        # positive control: a tuned flydsl row reaches the flydsl backend
        r = fly_rows[0]
        A = torch.randn(int(r["M"]), int(r["K"]), dtype=torch.bfloat16, device="cuda")
        B = torch.randn(int(r["N"]), int(r["K"]), dtype=torch.bfloat16, device="cuda")
        before = calls["n"]
        tg.gemm_a16w16(A, B, None if r["bias"] == "False" else torch.randn(int(r["N"]), dtype=torch.bfloat16,
                       device="cuda"), otype=eval(r["outdtype"]))
        tuned_hit = calls["n"] - before
        untuned_hits = before
    finally:
        tg.solMap["flydsl"] = orig_fly
    torch.cuda.synchronize()
    points.append(kb.value({"op": "gemm", "what": "untuned calls", "n_calls": real}, [float(real - untuned_hits)],
                           what="gemm_a16w16 calls at untuned shapes that did not reach the flydsl backend",
                           claimed=float(real),
                           unit="count", tolerance_pct=0.0, line=81))
    points.append(kb.value({"op": "gemm", "what": "tuned flydsl row call", "m": int(r["M"]), "n": int(r["N"]),
                            "k": int(r["K"])}, [float(tuned_hit)],
                           what="calls at a tuned flydsl row that reached the flydsl backend (positive control)",
                           claimed=1.0, unit="count", tolerance_pct=0.0, line=81))

    # ---- line 83: what flydsl_gemm hands the kernel ------------------------------------------------------------
    fk = tg._get_flydsl_gemm_kernels()
    orig_h = fk.flydsl_hgemm
    seen_h = []

    def spy(a, b, *args, **kw):
        res = orig_h(a, b, *args, **kw)
        seen_h.append({"bias": None if kw.get("bias") is None else str(kw["bias"].dtype),
                       "out_dtype": str(kw.get("out_dtype")), "ret": str(res.dtype), "policy": kw.get("policy")})
        return res

    def pick(bias, out, policy="ft"):
        for r in fly_rows:
            if r["bias"] == bias and r["outdtype"] == out and r["bpreshuffle"] == "False" \
                    and f"_p{policy}_" in r["kernelName"]:
                return r
        return None

    cases = []
    r16b, r32, r16 = pick("True", "torch.bfloat16"), pick("False", "torch.float32"), pick("False", "torch.bfloat16")
    # (row, bias dtype or None, label)
    if r16b: cases += [(r16b, torch.bfloat16, "bf16 out, bf16 bias"), (r16b, torch.float32, "bf16 out, fp32 bias")]
    if r32: cases += [(r32, None, "fp32 out, no bias"), (r32, torch.bfloat16, "fp32 out, bf16 bias")]
    if r16: cases += [(r16, None, "bf16 out, no bias")]
    fk.flydsl_hgemm = orig_h
    results = {}
    for row, bdt, label in cases:
        M, N, K = int(row["M"]), int(row["N"]), int(row["K"])
        torch.manual_seed(0)
        A = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        B = torch.randn(N, K, dtype=torch.bfloat16, device="cuda")
        bias = None if bdt is None else torch.randn(N, dtype=bdt, device="cuda")
        otype = eval(row["outdtype"])
        cfg = tg.get_GEMM_A16W16_config(M, N, K, row["bias"] == "True", "torch.bfloat16", str(otype), False, False, gfx, cu)
        if cfg["libtype"] != "flydsl":
            notes.append(f"{label}: lookup gave {cfg['libtype']}, not flydsl")
            continue
        seen_h.clear()
        fk.flydsl_hgemm = spy
        try:
            out = tg.flydsl_gemm(A, B, cfg["solidx"], bias, otype, config=cfg)
        finally:
            fk.flydsl_hgemm = orig_h
        torch.cuda.synchronize()
        ref = A.float() @ B.float().t() + (0 if bias is None else bias.float())
        rel = ((out.float() - ref).norm() / ref.norm()).item()
        not_bf16 = (out.float() != out.float().to(torch.bfloat16).float()).float().mean().item()
        h = seen_h[-1]
        results[label] = {"row": row["kernelName"], "M": M, "N": N, "K": K, **h, "result": str(out.dtype),
                          "rel_err": rel, "share_not_bf16": not_bf16}
        place = {"op": "gemm", "m": M, "n": N, "k": K, "out": str(otype), "bias": "none" if bdt is None else str(bdt)}
        points.append(kb.value(place, [0.0 if h["bias"] is None else 1.0], what=f"bias fused into the kernel ({label})",
                               claimed=None, unit="flag", line=83, **h))
        points.append(kb.value(place, [not_bf16], what=f"share of output elements not bf16-representable ({label})",
                               claimed=None, unit="share", line=83, kernel_ret=h["ret"], rel_err=rel))
    notes.append(f"flydsl_gemm captures: {results}")

    # ---- control: the fp32-out flydsl row's call under two labels ----------------------------------------------
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 4096}, workloads=[{"m": 1}]))
    row = r32 or r16
    M, N, K = int(row["M"]), int(row["N"]), int(row["K"])
    A = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
    B = torch.randn(N, K, dtype=torch.bfloat16, device="cuda")
    ot = eval(row["outdtype"])
    f = lambda: tg.gemm_a16w16(A, B, None, otype=ot)
    t = kb.time_arms(task, {"x": f, "y": f})
    points.append(kb.point({"op": "gemm", "m": M, "n": N, "k": K, "out": str(ot), "arm": "flydsl tuned row"},
                           t["x"], t["y"], labels=("flydsl row via gemm_a16w16", "same, second label"),
                           control=True, line=83))
    return {"points": points, "notes": notes,
            "finding": f"untuned lookups -> {libs} (flydsl {fly_default}); flydsl_gemm captures {results}"}
