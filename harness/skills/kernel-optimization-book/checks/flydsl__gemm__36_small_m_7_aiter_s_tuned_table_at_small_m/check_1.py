"""flydsl/gemm.md line 419 (small_m §7 aiter's tuned table at small M), unmarked:

"A row whose kernel name the catalog cannot parse falls through to the next candidate or the default, with only a
logged warning, and every `flydsl` row falls through silently when FlyDSL is not importable
(`tuned_gemm.py:163-175`). This aiter parses only `flydsl_gemm{stages}_..._split_k{s}_...` names; a name in any
other format (e.g. `flydsl_hgemm_..._ks7_...`) logs a warning and falls through. Re-tune instead of copying rows."

Part 1 (no GPU timing): feed aiter's get_GEMM_A16W16_tuned_config a table holding one row per name format and
record whether the row is used (1) or falls through (0), and whether a warning was logged; then, in a child
process where FlyDSL cannot be imported, whether a flydsl row falls through silently or raises.
Part 2 (timing): what falling through costs: the tuned flydsl row's kernel against the default aiter falls back
to (skinny or torch/hipBLASLt) at tuned small-M and one large-M shape.
"""
import subprocess
import sys
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__gemm__36_small_m_7_aiter_s_tuned_table_at_small_m", "page": "flydsl/gemm.md",
        "statements": [419]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
LINE = 419
BF16 = "torch.bfloat16"

CURRENT = "flydsl_hgemm_abf16_wbf16_bf16_t16x64x128x3_ks7_w1x4x1_bias0_ktail0_gm0_pft_gfx950"
NAMES = {
    "hgemm ..._ks7_... (the format the page says falls through)": CURRENT,
    "gemm{stages}_..._split_k{s}_... (the format the page says is parsed)":
        "flydsl_gemm3_abf16_wbf16_bf16_t16x64x128_split_k7_w1x4x1_bias0_ktail0_gm0_pft_gfx950",
    "hgemm with ktail1": CURRENT.replace("ktail0", "ktail1"),
    "hgemm tagged gfx942, looked up on gfx950": CURRENT.replace("gfx950", "gfx942"),
}

CHILD = r"""
import sys
sys.modules['flydsl'] = None            # FlyDSL not importable
import aiter.tuned_gemm as tg
row = {"libtype": "flydsl", "solidx": 0, "splitK": 7, "kernelName": %r}
key = ("gfx950", 256, 1, 2112, 7168, False, "torch.bfloat16", "torch.bfloat16", False, False)
tg.get_GEMM_A16W16_config_ = lambda: {key: row}
try:
    got = tg.get_GEMM_A16W16_tuned_config(1, 2112, 7168, False, "torch.bfloat16", "torch.bfloat16",
                                          gfx="gfx950", cu_num=256)
    print("RESULT", "used" if got is not None else "fell_through")
except BaseException as e:
    print("RESULT", "raised", type(e).__name__)
""" % CURRENT


def lookup(name):
    import aiter.tuned_gemm as tg
    row = {"libtype": "flydsl", "solidx": 0, "splitK": 7, "kernelName": name}
    key = ("gfx950", 256, 1, 2112, 7168, False, BF16, BF16, False, False)
    original, warn = tg.get_GEMM_A16W16_config_, tg.logger.warning
    warnings = []
    tg.get_GEMM_A16W16_config_ = lambda: {key: row}
    tg.logger.warning = lambda *a, **k: warnings.append(a)
    try:
        got = tg.get_GEMM_A16W16_tuned_config(1, 2112, 7168, False, BF16, BF16, gfx="gfx950", cu_num=256)
    finally:
        tg.get_GEMM_A16W16_config_, tg.logger.warning = original, warn
    return got is not None, len(warnings)


def table_row(m, n, k):
    import aiter.tuned_gemm as tg
    return tg.get_GEMM_A16W16_config_()[("gfx950", 256, m, n, k, False, BF16, BF16, False, False)]


def default_row(m, n, k):
    import aiter.tuned_gemm as tg
    if tg.is_skinny_default_shape(m, n, k, BF16, 256):
        return {"libtype": "skinny", "solidx": 2, "kernelName": ""}
    return {"libtype": "torch", "solidx": 0}


def runner(cfg):
    import aiter.tuned_gemm as tg
    fn = tg.solMap[cfg["libtype"]]

    def run(a, b, trans_b=True, bias=None, out_dtype=None, out=None, **_):
        return fn(a, b, cfg["solidx"], bias, out_dtype, None, None, None, False, config=cfg, out=out)
    return run


# (m, n, k): tuned flydsl rows of aiter's bf16 table, small M on both sides of K/N, and one M=1024 row
PLACES = [(1, 2112, 7168), (4, 256, 7168), (16, 3072, 1536), (64, 256, 7168), (1024, 256, 7168)]


def run():
    points = []
    for label, name in NAMES.items():
        used, warned = lookup(name)
        points.append(kb.value({"op": "gemm", "test": "tuned row lookup", "name format": label},
                               [float(used)], what="row used (1) or fell through (0)", unit="count", line=LINE))
        points.append(kb.value({"op": "gemm", "test": "warnings logged", "name format": label},
                               [float(warned)], what="warnings logged by the lookup", unit="count", line=LINE))
    child = subprocess.run([sys.executable, "-c", CHILD], capture_output=True, text=True, timeout=600)
    result = [l for l in child.stdout.splitlines() if l.startswith("RESULT")]
    outcome = result[-1] if result else "RESULT no output: " + child.stderr[-300:]
    points.append(kb.value({"op": "gemm", "test": "FlyDSL not importable", "outcome": outcome},
                           [1.0 if "fell_through" in outcome else 0.0],
                           what="flydsl row fell through silently (1) or not (0)", unit="count", line=LINE))

    found = []
    for m, n, k in PLACES:
        tuned, fallback = table_row(m, n, k), default_row(m, n, k)
        assert tuned["libtype"] == "flydsl", tuned
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        arms = {"tuned": runner(tuned), "fallback": runner(fallback)}
        for arm, fn in arms.items():
            snr = kb.accuracy(task, fn, case)["out"]["snr_db"]
            assert snr > 30, (case, arm, snr)
        times = kb.time_kernels(task, case, arms)
        ks = tuned["kernelName"].split("_ks")[1].split("_")[0]
        place = {"op": "gemm", "m": m, "n": n, "k": k}
        labels = (f"tuned flydsl hgemm row ({tuned['kernelName'].split('_t')[1].split('_')[0]}, split-K {ks})",
                  f"row fell through: aiter default {fallback['libtype']}")
        points.append(kb.point(place, times["tuned"], times["fallback"], labels=labels, claim=None, line=LINE))
        found.append(f"m={m} n={n} k={k}: tuned {sorted(times['tuned'])[8]:.2f} us, "
                     f"{fallback['libtype']} {sorted(times['fallback'])[8]:.2f} us")
        if (m, n, k) == PLACES[0]:
            c = kb.time_kernels(task, case, {"tuned": arms["tuned"], "tuned again": arms["tuned"]})
            points.append(kb.point(place, c["tuned"], c["tuned again"], labels=("tuned flydsl row", "same arm"),
                                   control=True, line=LINE))
    return {"points": points, "finding": "; ".join(found)}
