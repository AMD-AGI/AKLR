"""moe/grouped_variable_k.md section 10, line 210 (E27): "Timing every candidate at both betas on a tensorwise
wgrad (two projections x G = 24 and G = 32), the beta=0 winner differed from the beta=1 winner in two of four
cases, both at G = 24. A race at beta=0 picked a config 2.4% slower in 4 of 6 runs on one case; ranking at the
caller's beta picked the better one 6 of 6 ..."

The FP8 grouped wgrad of E27 (Primus-Turbo) is not on this machine and AKLR's gemm contract has beta=0 only, so
this measures the general relation on a stand-in: a Triton bf16 GEMM whose output is one expert's wgrad tile
(gpt-oss-20b: down 2880x2880, gate_up 5760x2880, K = tokens of the expert), four tile configs, each at beta=0
and at beta=1 (fp32 accumulator read back in the epilogue). Per place and beta, every config is compared with
the 128x128 config; the ranking at beta=0 and at beta=1 is read from those points.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_variable_k__10_10_beta_1_accumulating_into_an_existing_",
        "page": "moe/grouped_variable_k.md", "statements": [210]}
HERE = Path(__file__).resolve().parent
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
# (m = output rows, n = output cols, k = tokens of the expert)
PLACES = [(2880, 2880, 128), (2880, 2880, 512), (2880, 2880, 2048), (2880, 2880, 8192), (5760, 2880, 512), (5760, 2880, 2048), (5760, 2880, 8192)]
REF = "128x128"


def run():
    tg = kb.load_dir(HERE / "tgemm")
    points, ranks = [], []
    for m, n, k in PLACES:
        task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        arms = {}
        for cfg in tg.CONFIGS:
            for beta in (0, 1):
                fn = tg.make(cfg, beta)
                acc = kb.accuracy(task, fn, case)
                snr = min(v.get("snr_db", -1) for v in acc.values())
                assert snr > 40, (cfg, beta, acc)  # bf16 output against the baseline: held to 40 dB
                arms[f"{cfg} beta{beta}"] = fn
        call = task.kernel_call(case)
        fns = {lab: (lambda f=f: f(**call)) for lab, f in arms.items()}
        fns["control"] = lambda f=arms[f"{REF} beta0"]: f(**call)
        t = kb.time_arms(task, fns, rounds=16)
        for name in list(t):
            t[name] = kb._at_case(t[name], case)
        for beta in (0, 1):
            place = {"op": "gemm_wgrad_tile_beta", "m": m, "n": n, "k": k, "beta": beta}
            for cfg in tg.CONFIGS:
                if cfg != REF:
                    points.append(kb.point(place, t[f"{cfg} beta{beta}"], t[f"{REF} beta{beta}"],
                                           labels=(f"tile {cfg}", f"tile {REF}"), original=False, line=210))
            med = {cfg: kb.statistics.median(t[f"{cfg} beta{beta}"]) for cfg in tg.CONFIGS}
            ranks.append(f"m{m} n{n} k{k} beta{beta}: " + " < ".join(f"{c} {med[c]:.1f}" for c in sorted(med, key=med.get)))
        place = {"op": "gemm_wgrad_tile_beta", "m": m, "n": n, "k": k, "beta": 0}
        if k == 2048 and m == 2880:
            points.append(kb.point(place, t["control"], t[f"{REF} beta0"], labels=(f"tile {REF}", f"tile {REF}"),
                                   control=True, line=210))
        for cfg in tg.CONFIGS:  # read-back cost of each config
            pb = {"op": "gemm_wgrad_tile_beta", "m": m, "n": n, "k": k, "tile": cfg}
            points.append(kb.point(pb, t[f"{cfg} beta1"], t[f"{cfg} beta0"], labels=("beta1 read-back", "beta0"),
                                   original=False, line=210))
    return {"points": points, "finding": " | ".join(ranks)}
