"""moe/grouped_tile_pricing.md §6 "Short tiles: where grouped loses to dense", lines 187-205.

The statements under test (E34, E35, E36) were measured on Primus-Turbo's grouped MXFP4 / MXFP8 NT kernels and an
fp8 per-tensor wgrad, none of which is on this machine. What the section rests on is a general relation, and that is
what this check measures, on a delivered dense kernel that is here:

  - line 189/191: a GEMM tile prices as T_tile = F + n * P (n K iterations of P each, F fixed per tile), fitted from
    a K sweep; read F and P here.
  - line 193/202: at equal FLOPs, many short tiles (few K iterations) lose to few long ones because F is paid once
    per tile ("tile length", "F share of the wall").

Kernel: the delivered FlyDSL fp8 blockwise-scaled GEMM n=4096 k=4096 (78e6bbcadf087b68), re-parametrised in K with
one fixed workgroup structure (128x128 tile, 4x4 16x16 wave tiles, 2 LDS stages, SCHED 1): folders k512 ... k8192.
At m=1024 the grid is 8 x 32 = 256 tiles, one per CU: the wall is one tile's time, so the K sweep there reads
T_tile(n) directly (n = K / 128).
"""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_tile_pricing__06_6_short_tiles_where_grouped_loses_to_den",
        "page": "moe/grouped_tile_pricing.md", "statements": [191, 193, 198, 202]}

HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a8w8_blockwise_scaled_b_shuffled_n4096_k4096/78e6bbcadf087b68.json"
KS = (512, 1024, 2048, 4096, 8192)
SNR_DB = 30.0  # bf16 output of an fp8 GEMM: the variants read ~40+ dB against the baseline; 30 dB rejects a wrong one
# equal FLOPs (m * k = const at n = 4096): few long tiles (arm a) against many short ones (arm b)
# grid sweep at fixed K: 256, 512, 1024, 2048 tiles = 1, 2, 4, 8 tiles per CU
M_SWEEP, M_SWEEP_KS = (1024, 2048, 4096, 8192), (1024, 4096)
PAIRS = ((1024, 8192, 8192, 1024), (1024, 4096, 4096, 1024), (1024, 2048, 4096, 512), (2048, 4096, 8192, 1024))


def _task(k, ms):
    return kb.Task(kb.schema_text(TEMPLATE, axes={"k": k, "scale_columns": k // 128},
                                  workloads=[{"m": m} for m in ms]))


def _checked(task, kernel, case):
    report = kb.accuracy(task, kernel.run, case)
    snr = min(item.get("snr_db", -1e9) for item in report.values())
    if not snr >= SNR_DB:
        raise RuntimeError(f"{case}: variant output off ({report})")
    return snr


def run():
    points = []
    kernels = {k: kb.load_dir(HERE / f"k{k}") for k in KS}
    needed = {k: {1024} for k in KS}
    for ma, ka, mb, kb_ in PAIRS:
        needed[ka].add(ma)
        needed[kb_].add(mb)
    for k in M_SWEEP_KS:
        needed[k].update(M_SWEEP)
    tasks = {k: _task(k, sorted(ms)) for k, ms in needed.items()}
    snrs = {}
    for k, task in tasks.items():
        for case in task.cases:
            snrs[(k, case)] = _checked(task, kernels[k], case)

    # K sweep at m = 1024 (256 tiles, one per CU): all five K in one round set, paired
    calls = {k: tasks[k].kernel_call("m=1024") for k in KS}
    arms = {f"k{k}": (lambda k=k: kernels[k].run(**calls[k])) for k in KS}
    arms["k4096 again"] = lambda: kernels[4096].run(**calls[4096])
    times = kb.time_arms(tasks[4096], arms)
    med = {k: statistics.median(times[f"k{k}"]) for k in KS}
    for k in KS:
        points.append(kb.value({"op": "gemm_a8w8_blockwise", "n": 4096, "k": k, "m": 1024, "tiles": 256},
                               times[f"k{k}"], what=f"wall = one 128x128 tile of {k // 128} K iterations", line=191))
    points.append(kb.point({"op": "gemm_a8w8_blockwise", "n": 4096, "k": 4096, "m": 1024},
                           times["k4096"], times["k4096 again"], labels=("k4096", "k4096 again"), control=True,
                           line=191))
    # least-squares fit T = F + n * P over the sweep, and per round so the value carries a spread
    ns = [k // 128 for k in KS]

    def fit(ts):
        nbar, tbar = statistics.fmean(ns), statistics.fmean(ts)
        p = sum((n - nbar) * (t - tbar) for n, t in zip(ns, ts)) / sum((n - nbar) ** 2 for n in ns)
        return tbar - p * nbar, p

    per_round = [fit([times[f"k{k}"][i] for k in KS]) for i in range(len(times["k512"]))]
    place = {"op": "gemm_a8w8_blockwise", "n": 4096, "m": 1024, "tiles": 256, "k_sweep": "512-8192"}
    points.append(kb.value(place, [f for f, _ in per_round], what="F, fixed cost per tile (fit)", line=191))
    points.append(kb.value(place, [p for _, p in per_round], what="P, cost per K iteration of 128 (fit)", line=191))
    f_all, p_all = fit([med[k] for k in KS])
    resid = max(abs(med[k] - (f_all + p_all * (k // 128))) / med[k] for k in KS)
    points.append(kb.value(place, [100.0 * f_all / med[k] for k in KS], what="F share of the wall over the sweep",
                           unit="%", line=193))

    # grid sweep: is F paid per tile? T(rounds) = T0 + rounds * R; F per tile would make R = T_tile(n) = F + n * P
    rounds_of = {m: (m // 128) * 32 // 256 for m in M_SWEEP}
    marginal = {}
    for k in M_SWEEP_KS:
        mcalls = {m: tasks[k].kernel_call(f"m={m}") for m in M_SWEEP}
        t = kb.time_arms(tasks[k], {f"m{m}": (lambda m=m: kernels[k].run(**mcalls[m])) for m in M_SWEEP})
        for m in M_SWEEP:
            points.append(kb.value({"op": "gemm_a8w8_blockwise", "n": 4096, "k": k, "m": m,
                                    "tiles": rounds_of[m] * 256}, t[f"m{m}"],
                                   what=f"wall, {rounds_of[m]} tiles of {k // 128} K it per CU", line=202))
        rs = [rounds_of[m] for m in M_SWEEP]
        rbar = statistics.fmean(rs)
        per = []
        for i in range(len(t[f"m{M_SWEEP[0]}"])):
            ts = [t[f"m{m}"][i] for m in M_SWEEP]
            tbar = statistics.fmean(ts)
            per.append(sum((r - rbar) * (x - tbar) for r, x in zip(rs, ts)) / sum((r - rbar) ** 2 for r in rs))
        marginal[k] = statistics.median(per)
        points.append(kb.value({"op": "gemm_a8w8_blockwise", "n": 4096, "k": k, "m_sweep": "1024-8192"}, per,
                               what=f"marginal cost of one more tile per CU (fit), against n*P = {k // 128} * P",
                               claimed=round(f_all + p_all * (k // 128), 3), line=202))

    # equal FLOPs: few long tiles (a) against many short tiles (b); the section says a is faster
    for ma, ka, mb, kb_ in PAIRS:
        ca, cb = tasks[ka].kernel_call(f"m={ma}"), tasks[kb_].kernel_call(f"m={mb}")
        ta = (ma // 128) * 32
        tb = (mb // 128) * 32
        t = kb.time_arms(tasks[ka], {"long": lambda ca=ca, ka=ka: kernels[ka].run(**ca),
                                     "short": lambda cb=cb, kb_=kb_: kernels[kb_].run(**cb)})
        points.append(kb.point(
            {"op": "gemm_a8w8_blockwise", "n": 4096, "flops_m_x_k": ma * ka,
             "long": f"m{ma} k{ka}: {ta} tiles x {ka // 128} K it", "short": f"m{mb} k{kb_}: {tb} tiles x {kb_ // 128} K it"},
            t["long"], t["short"],
            labels=(f"{ta} tiles of {ka // 128} K it", f"{tb} tiles of {kb_ // 128} K it"), claim="a", line=193))

    return {"points": points, "finding": (
        f"m=1024 K sweep (256 tiles, 1/CU): medians {', '.join(f'k{k} {med[k]:.2f}' for k in KS)} us; "
        f"fit F={f_all:.2f} us, P={p_all:.3f} us per 128-K iteration, worst residual {100 * resid:.1f}%; "
        f"one more tile per CU costs {', '.join(f'k{k} {marginal[k]:.2f} us (F+nP {f_all + p_all * (k // 128):.2f}, nP {p_all * (k // 128):.2f})' for k in M_SWEEP_KS)}; "
        f"min SNR {min(snrs.values()):.1f} dB")}
