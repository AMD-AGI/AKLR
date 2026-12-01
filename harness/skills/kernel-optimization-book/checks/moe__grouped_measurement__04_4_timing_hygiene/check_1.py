"""moe/grouped_measurement.md §4 Timing hygiene, line 116 (evidence E10):
"Freeze the denominator. ... Use a copy of the base kernel that the work cannot touch, measured in the same
interleaved window, plus a live guard on the other point. Set the guard's tolerance from its measured spread:
(field, E10) a min-of-four guard at 0.99 failed the baseline itself (its own spread reached 0.984); a geometric
mean at 0.98 passed."

E10 was a Turbo-fork fp8 wgrad (not on this machine). The relation it states is general: the spread of a guard
that compares a kernel with an untouched copy of itself, and how a min-of-four reading and a geometric mean of
four sit against 0.99 and 0.98. Measured here on a delivered fused-MoE FlyDSL kernel (fp4, 32 experts, top-2,
model dim 4096, inter dim 4096) at several token counts: arm 'frozen copy' is the kernel's sources unpacked and
loaded as their own module, arm 'live' is the delivered kernel as AKLR builds it; both identical code. A guard
reading is four consecutive paired rounds (frozen/live ratio per round): min of the four, geomean of the four.
"""
import math
import statistics
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_measurement__04_4_timing_hygiene", "page": "moe/grouped_measurement.md",
        "statements": [116]}

TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_has_expert_mask_shuffled_16x16_model_dim4096"
            "_n_experts32_topk2_inter_dim4096_global_experts257/f177ca7a63aba628.json")
TOKENS = [16, 128, 512, 2048, 8192]
ROUNDS = 16


def run():
    points = []
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": t} for t in TOKENS]))
    live = kb.load_impl(TEMPLATE)
    frozen = kb.load_dir(kb.unpack_impl(TEMPLATE))
    all_min, all_gm = [], []
    for case in task.cases:
        tokens = int(kb._case_axes(case)["n_tokens"])
        acc_live = kb.accuracy(task, live.run, case)
        acc_frozen = kb.accuracy(task, frozen.run, case)
        print(case, "live", acc_live, "frozen", acc_frozen, flush=True)
        times = kb.time_kernels(task, case, {"frozen": frozen.run, "live": live.run}, rounds=ROUNDS)
        # the same guard with the frozen copy on tensors of its own (another allocation of the same inputs)
        own = task.kernel_call(case)
        shared = task.kernel_call(case)
        sep = {name: kb._at_case(v, case) for name, v in kb.time_arms(
            task, {"frozen_own": lambda: frozen.run(**own), "live": lambda: live.run(**shared)},
            rounds=ROUNDS).items()}
        place = {"op": "fused_moe", "n_tokens": tokens, "n_experts": 32, "topk": 2, "model_dim": 4096,
                 "inter_dim": 4096}
        points.append(kb.point(place, times["frozen"], times["live"],
                               labels=("frozen copy (own module)", "live delivered build"),
                               claim="tie", control=True, line=116))
        points.append(kb.point(dict(place, tensors="separate"), sep["frozen_own"], sep["live"],
                               labels=("frozen copy (own module), own tensors", "live delivered build"),
                               claim="tie", control=True, line=116))
        for tensors, (fz, lv) in (("same", (times["frozen"], times["live"])),
                                  ("separate", (sep["frozen_own"], sep["live"]))):
            add_guard(points, dict(place, tensors=tensors), case, fz, lv, all_min, all_gm)
    return {"points": points,
            "finding": f"identical code, guard readings over all places: min-of-four lowest {min(all_min):.4f} "
                       f"({sum(m < 0.99 for m in all_min)}/{len(all_min)} below 0.99), geomean lowest "
                       f"{min(all_gm):.4f} ({sum(g < 0.98 for g in all_gm)}/{len(all_gm)} below 0.98)"}


def add_guard(points, place, case, fz, lv, all_min, all_gm):
        ratios = [f / l for f, l in zip(fz, lv)]
        probes = [ratios[i:i + 4] for i in range(0, len(ratios) - 3, 4)]
        mins = [min(p) for p in probes]
        gms = [math.exp(statistics.fmean(math.log(r) for r in p)) for p in probes]
        all_min += mins
        all_gm += gms
        print(case, "per-round frozen/live", [round(r, 4) for r in ratios], "min4", mins, "gm4", gms, flush=True)
        points.append(kb.value(dict(place, guard="min of four"), kb._at_case(mins, case), unit="ratio",
                               what="guard reading, min of four frozen/live round ratios (identical code)",
                               claimed=None, line=116))
        points.append(kb.value(dict(place, guard="geomean of four"), kb._at_case(gms, case), unit="ratio",
                               what="guard reading, geomean of four frozen/live round ratios (identical code)",
                               claimed=None, line=116))
        points.append(kb.value(dict(place, guard="fraction failing"),
                               kb._at_case([sum(m < 0.99 for m in mins) / len(mins),
                                            sum(g < 0.98 for g in gms) / len(gms)], case), unit="fraction",
                               what="fraction of guard readings failing: [min-of-four < 0.99, geomean < 0.98]",
                               line=116))
