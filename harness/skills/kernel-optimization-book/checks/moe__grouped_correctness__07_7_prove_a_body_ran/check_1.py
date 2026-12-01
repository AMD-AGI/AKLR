"""moe/grouped_correctness.md, section 7 "Prove a body ran":

  113 "A boundary or tail body guarded by a runtime predicate can pass every gate because it never executes."
  114 "Poison an address only that body uses (e.g. its scale offset) and check that SNR collapses only on the
       distribution that triggers it. (field, E9) Balanced: 55.42 / 55.47 dB, unchanged; skewed (3.6% of blocks
       with a ragged remainder): 17.90 / 17.07 dB."
  118 "To price the code a body adds even when it does not run, make its predicate false at run time ...; a
       constant lets dead-code elimination delete the body, and the arm collapses into the baseline."

E9's kernel (Primus-Turbo gpt-oss MXFP4 grouped NT, a training kernel) is not on this machine. The relation is
measured on a kernel built for it here: tailgemm/ (Triton bf16 GEMM, 64x64 tiles, the last ragged M tile taken by a
separate tail body), in the gemm task at n 1024, k 7168. The axis that decides whether the tail body runs is
m mod 64 (balanced: 0, no ragged tile; ragged: 1..63 rows in the last tile); the axis that sets how far SNR falls
is the share of output rows the body writes.
"""
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_correctness__07_7_prove_a_body_ran", "page": "moe/grouped_correctness.md",
        "statements": [113, 114, 118]}
HERE = Path(__file__).resolve().parent / "tailgemm"
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
N, K, BM = 1024, 7168, 64
ARMS = {
    "masked loads every tile, no tail body": "masked",
    "unmasked main + tail body, runtime predicate row_end>M": "tail_rt",
    "unmasked main + tail body, runtime-false predicate M<0": "tail_false",
    "unmasked main + tail body, constexpr-false predicate": "tail_const",
    "unmasked main only, no tail body": "nobody",
    "tail body poisoned (A row +64), runtime predicate row_end>M": "tail_rt_poison",
    "tail body poisoned (A row +64), runtime-false predicate M<0": "tail_false_poison",
}


def _instructions(handle) -> int:
    text = handle.asm["amdgcn"]
    return sum(1 for line in text.splitlines() if re.match(r"^\s+(s_|v_|buffer_|global_|ds_|flat_|scratch_)", line))


def run():
    points = []
    mods = {key: kb.load_dir(HERE, entry=f"{key}.py") for key in ARMS.values()}
    # --- 113/114: poison the tail body's A address; SNR against the baseline at balanced and ragged m ---
    snr_ms = [64, 1024, 4096, 65, 1000, 4097, 4127, 4159]
    task = kb.Task(kb.schema_text(GEMM, axes={"n": N, "k": K}, workloads=[{"m": m} for m in snr_ms]))
    for case in task.cases:
        m = int(case.split("=")[1])
        ragged = m % BM
        snr = {key: kb.accuracy(task, mods[key].run, case)["out"]["snr_db"] for key in ARMS.values()}
        clean = snr["tail_rt"]
        place = {"op": "gemm", "n": N, "k": K, "m": m, "ragged_rows": ragged,
                 "ragged_row_share": round(ragged / m, 5)}
        # a poisoned body that runs zeroes its rows: SNR = 10 log10(m / ragged rows); one that does not run: clean
        want = 10 * math.log10(m / ragged) if ragged else clean
        points.append(kb.value({**place, "arm": "tail body poisoned, runtime predicate"}, [snr["tail_rt_poison"]],
                               what="SNR (dB) of the poisoned tail body behind the real predicate", unit="dB",
                               claimed=want, tolerance_pct=5.0, line=114, clean_snr_db=clean))
        points.append(kb.value({**place, "arm": "tail body poisoned, runtime-false predicate"},
                               [snr["tail_false_poison"]], what="SNR (dB) of a poisoned tail body that never runs",
                               unit="dB", claimed=clean, tolerance_pct=1.0, line=113, clean_snr_db=clean))
        for key in ("masked", "tail_rt", "tail_false", "tail_const", "nobody"):
            points.append(kb.value({**place, "arm": key}, [snr[key]], what=f"SNR (dB) of unpoisoned arm {key}",
                                   unit="dB", line=113))
    # --- 118: code size of each arm (amdgcn instructions in the compiled kernel) ---
    sizes = {}
    for key in ("masked", "tail_rt", "tail_false", "tail_const", "nobody", "tail_rt_poison"):
        handle = next(iter(mods[key].LAST.values()))
        sizes[key] = _instructions(handle)
        claimed = None
        if key == "tail_const":
            claimed = None  # compared with nobody below
        points.append(kb.value({"op": "gemm", "n": N, "k": K, "arm": key}, [float(sizes[key])],
                               what=f"amdgcn instructions of {key}", unit="instructions", line=118))
    points.append(kb.value({"op": "gemm", "n": N, "k": K, "arm": "tail_const minus nobody"},
                           [float(sizes["tail_const"] - sizes["nobody"])],
                           what="instructions the constexpr-false body leaves (0: DCE deleted it)",
                           unit="instructions", line=118))
    points.append(kb.value({"op": "gemm", "n": N, "k": K, "arm": "tail_false minus nobody"},
                           [float(sizes["tail_false"] - sizes["nobody"])],
                           what="instructions the runtime-false body keeps", unit="instructions", line=118))
    # --- 118: time of the body that does not run, at balanced m (and the real tail at a ragged m) ---
    time_ms = [256, 1024, 4096, 4159]
    ttask = kb.Task(kb.schema_text(GEMM, axes={"n": N, "k": K}, workloads=[{"m": m} for m in time_ms]))
    for case in ttask.cases:
        m = int(case.split("=")[1])
        place = {"op": "gemm", "n": N, "k": K, "m": m, "ragged_rows": m % BM}
        arms = {"nobody": mods["nobody"].run, "nobody_again": mods["nobody"].run,
                "tail_false": mods["tail_false"].run, "tail_const": mods["tail_const"].run,
                "tail_rt": mods["tail_rt"].run, "masked": mods["masked"].run}
        times = kb.time_kernels(ttask, case, arms)
        if m == 4096:
            points.append(kb.point(place, times["nobody"], times["nobody_again"], control=True, line=118,
                                   labels=("unmasked main only (control)", "unmasked main only (control)")))
        points.append(kb.point(place, times["nobody"], times["tail_const"], claim="tie", line=118,
                               labels=("unmasked main only, no tail body",
                                       "tail body behind constexpr-false predicate")))
        points.append(kb.point(place, times["nobody"], times["tail_false"], line=118,
                               labels=("unmasked main only, no tail body",
                                       "tail body behind runtime-false predicate (M<0)")))
        points.append(kb.point(place, times["tail_rt"], times["masked"], line=118,
                               labels=("unmasked main + tail body (runtime predicate)",
                                       "masked loads every tile, no tail body")))
    return {"points": points, "finding": (
        f"poisoned tail body: SNR falls to 10log10(m/ragged rows) only where m%64!=0 and stays at the clean value "
        f"at balanced m; the same poison behind a runtime-false predicate changes nothing; instructions "
        f"{sizes}")}
