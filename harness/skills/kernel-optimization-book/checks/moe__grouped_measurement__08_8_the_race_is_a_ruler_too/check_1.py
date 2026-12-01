"""moe/grouped_measurement.md §8 "The race is a ruler too", line 177 (evidence E21):

"Turbo's fp8 NT/NN race scores candidates on balanced synthetic offsets at two canonical sizes, 1024 and 8192
tokens per group (...), and its wgrad race on a balanced load only (...). *(field, E21)* An NN dgrad arm that won
at the deployed size could not pass the race's 1.5% adoption margin (`_NP_RACE_MARGIN`) at the two race points
(...). Check what the race picks at the deployed size and under skew; the remedies are in
`grouped_host_autotune.md`."

E21: (num_xcd, group_m) = (8, 4) read +2.5-2.9% at the deployed 4096 tokens per expert and -0.94% / +0.54% at the
race's 1024 / 8192 (gpt-oss-20b down-proj padN dgrad NN, tensorwise fp8, Turbo fork).

The Turbo fork is not on this machine. The general relation (a tile-order knob's gain at the deployed token count
is not what a race at two other token counts reads, and a 1.5% margin decides it) is measured here on the
group_m knob of a delivered fp8 blockwise-scaled Triton GEMM (aiter gemm n3072 k1536, `_wide_kernel` path, which
the delivered builder runs for 1024 < m, m % bm == 0). Arms: the same kernel with group_m forced to 2, 4, 8
(gm2/gm4/gm8 folders; the delivered builder picks 2 at m <= 2048, 4 above). m plays the part of tokens per group;
m = 2048 and 8192 play the race points, 4096 the deployed size, 3072/5120/6144 the sizes between.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_measurement__08_8_the_race_is_a_ruler_too", "page": "moe/grouped_measurement.md",
        "statements": [177]}

HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/triton/gemm_a8w8_blockwise_scaled_n3072_k1536/a93ffba3bd75cf4c.json"
MS = [2048, 3072, 4096, 5120, 6144, 8192]
RACE = {2048, 8192}
DEPLOYED = 4096


def run():
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": m} for m in MS], language="triton"))
    arms = {g: kb.load_dir(HERE / g, entry="main.py") for g in ("gm2", "gm4", "gm8")}
    names = {"gm2": "group_m 2 tile swizzle", "gm4": "group_m 4 tile swizzle", "gm8": "group_m 8 tile swizzle"}
    points, notes = [], []
    for case in task.cases:
        m = int(case.split("=")[1])
        ref = kb.accuracy(task, arms["gm4"].run, case)["out"]["snr_db"]
        for g, k in arms.items():
            snr = kb.accuracy(task, k.run, case)["out"]["snr_db"]
            assert snr >= ref - 1.0 and snr > 60, (case, g, snr, ref)
        fns = {g: k.run for g, k in arms.items()}
        if m == DEPLOYED:
            fns["gm4_again"] = arms["gm4"].run
        t = kb.time_kernels(task, case, fns)
        role = "race point" if m in RACE else ("deployed size" if m == DEPLOYED else "between")
        place = {"op": "gemm", "n": 3072, "k": 1536, "m": m, "dtype": "fp8 blockwise 1x128/128x128",
                 "kernel": "triton _wide_kernel", "role": role}
        points.append(kb.point(place, t["gm2"], t["gm4"], labels=(names["gm2"], names["gm4"]), line=177))
        points.append(kb.point(place, t["gm8"], t["gm4"], labels=(names["gm8"], names["gm4"]), line=177))
        if m == DEPLOYED:
            points.append(kb.point(place, t["gm4_again"], t["gm4"], labels=(names["gm4"], names["gm4"] + " again"),
                                   control=True, line=177))
        med = {g: sorted(v)[len(v) // 2] for g, v in t.items()}
        notes.append(f"m={m}: " + ", ".join(f"{g} {v:.2f}us" for g, v in med.items()))
    return {"points": points,
            "finding": "group_m 2/4/8 of an fp8 blockwise Triton GEMM n3072 k1536 across m 2048-8192: " + "; ".join(notes)}
