"""moe/grouped_measurement.md, section 2, line 61 (unmarked):

  "| Groups per call (local experts = experts / EP, the expert-parallel degree) | bands, tiles per group and skew
   change with G; tunings do not transfer |"

Tested as: a fused MoE kernel tuned at one G (local experts), run at another G of the same model, against the kernel
tuned there. Two delivered fp8 fused MoE kernels of one model (model dim 4096, inter 2048, top-6, 256 global
experts): one tuned for 32 local experts (EP 8), one for 64 (EP 4), both for n_tokens 16..256. Each is run on the
other's task; the statement predicts that at each G the kernel tuned there wins ("a"). A foreign kernel that does not
run, or whose output misses the bound (the native kernel's own SNR at that case, less 3 dB), is reported as such.
"""
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_measurement__02_2_lock_the_deployment_s_operating_point",
        "page": "moe/grouped_measurement.md", "statements": [61]}

ROOT = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
FAMILY = "fused_moe_interleave_has_expert_mask_has_swiglu_limit_gate_up_interleaved_model_dim4096_n_experts{}_topk6_inter_dim2048_global_experts256"
TUNED = {32: ROOT + FAMILY.format(32) + "/bb6ccce6542567b1.json",
         64: ROOT + FAMILY.format(64) + "/adceb630ed50ab0b.json"}
TOKENS = [16, 64, 256]


def run():
    points, notes = [], []
    kernels = {g: kb.load_impl(path) for g, path in TUNED.items()}
    for g, other in ((32, 64), (64, 32)):
        task = kb.Task(kb.schema_text(TUNED[g], workloads=[{"n_tokens": t} for t in TOKENS]))
        native, foreign = f"tuned at G={g} (native)", f"tuned at G={other}"
        for case in task.cases:
            t = int(kb._case_axes(case)["n_tokens"])
            place = {"op": "fused_moe", "model_dim": 4096, "inter_dim": 2048, "topk": 6, "global_experts": 256,
                     "n_experts": g, "n_tokens": t}
            acc_n = kb.accuracy(task, kernels[g].run, case)["out"]
            try:
                acc_f = kb.accuracy(task, kernels[other].run, case)["out"]
            except Exception as e:  # noqa: BLE001 - a kernel tuned elsewhere may refuse this G
                notes.append(f"G={g} {case}: kernel {foreign} does not run here: {type(e).__name__}: {str(e)[:160]}")
                continue
            notes.append(f"G={g} {case}: SNR native {acc_n.get('snr_db')}, foreign {acc_f.get('snr_db')}")
            if not acc_f.get("snr_db", -1e9) >= acc_n.get("snr_db", 0) - 3:
                notes.append(f"G={g} {case}: kernel {foreign} misses the bound: not timed")
                continue
            times = kb.time_kernels(task, case, {native: kernels[g].run, foreign: kernels[other].run,
                                                 native + " again": kernels[g].run})
            points.append(kb.point(place, times[native], times[native + " again"],
                                   labels=(native, native + " again"), control=True, line=61))
            points.append(kb.point(place, times[native], times[foreign], labels=(native, foreign), claim="a",
                                   original=False, line=61))
    return {"points": points, "notes": notes,
            "finding": "whether a fused MoE kernel tuned at one local-expert count G loses at another G"}
