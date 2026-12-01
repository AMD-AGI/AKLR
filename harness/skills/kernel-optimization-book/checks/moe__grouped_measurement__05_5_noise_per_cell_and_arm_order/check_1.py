"""moe/grouped_measurement.md, section 5 "Noise per cell and arm order", lines 133, 137, 139, 141 (E12-E15).

133 "The floor belongs to the cell. ... a code-identical control arm read -0.02% on a balanced cell and +1.39% on a
    skewed cell ... to resolve under ~1.5% on a skewed cell, add samples or detrend" (E12)
137 "Single cells swing more than aggregates. One wgrad cell moved +-2.5% run to run on identical code. Decide on
    paired differences, not on one cell's reading." (E13)
139 "Detrend with an in-run control arm. A control arm drifted 1.8% over six back-to-back runs" (E14)
141 "Arm order ... The first arm of a batch runs cold ... cells a knob could not touch read ~0.5 pp low in whichever
    arm ran first." (E15)

The evidence is on gpt-oss training grouped GEMMs of a Turbo fork (not on this machine). The relations are general
ones about the ruler, measured here on the delivered FlyDSL fused_moe (model_dim 4096, 256 experts, top-1,
inter_dim 512) with AKLR's ruler, on balanced routing (the schema's uniform draw) and on skewed routing (every token
routed to one of 16 hot experts), at n_tokens 16, 512 and 8192.
Per cell: one time_arms call of three arms on the same tensors: the delivered kernel twice (two builds, code
identical: the control) and aiter's baseline. Then, at two cells, three back-to-back single-arm batches of the
delivered kernel (A, A', A) to read the cost of running first in a batch sequence.
"""
import math
import random
import statistics
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_measurement__05_5_noise_per_cell_and_arm_order", "page": "moe/grouped_measurement.md",
        "statements": [133, 137, 139, 141]}

IMPL = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim4096_n_experts256_topk1"
        "_inter_dim512/0406d4dde7c767c3.json")
TOKENS = [16, 512, 8192]
HOT = 16
ROUNDS = 16


def skew(call, api, seed=1):
    import torch
    ids = call["topk_ids"]
    n, k = ids.shape
    g = torch.Generator(device="cpu").manual_seed(seed)
    picks = torch.stack([torch.randperm(HOT, generator=g)[:k] for _ in range(n)]).to(torch.int32).to(ids.device)
    ids.copy_(picks)
    api["topk_ids"].copy_(picks)


def run():
    import torch
    task = kb.Task(kb.schema_text(IMPL, workloads=[{"n_tokens": t} for t in TOKENS]))
    one = kb.load_impl(IMPL)
    two = kb.load_dir(kb.unpack_impl(IMPL))  # same sources, its own package and build
    base = task.contract.baseline.baseline
    points, notes = [], []
    for case in task.cases:
        t = int(kb._case_axes(case)["n_tokens"])
        for routing in ("balanced", "skewed"):
            call = task.kernel_call(case)
            api = task.api_call(case)
            if routing == "skewed":
                skew(call, api)
            # accuracy on these exact tensors
            ref = base(**api)["out"] if not torch.is_tensor(base(**api)) else base(**api)
            one.run(**call); torch.cuda.synchronize()
            got = call["out"].double(); r = ref.double()
            snr = 10 * math.log10(float((r * r).sum()) / max(float(((got - r) ** 2).sum()), 1e-30))
            notes.append(f"{case} {routing} snr_db={snr:.1f}")
            if snr < 20:
                raise RuntimeError(f"delivered kernel wrong at {case} {routing}: snr {snr:.1f} dB")
            names = ["delivered", "delivered_copy", "baseline"]
            arms = {"delivered": lambda: one.run(**call), "delivered_copy": lambda: two.run(**call),
                    "baseline": lambda: base(**api)}
            times = kb.time_arms(task, arms, rounds=ROUNDS)
            A, A2, B = (kb._at_case(times[n], case) for n in names)
            place = {"op": "fused_moe", "model_dim": 4096, "n_experts": 256, "topk": 1, "inter_dim": 512,
                     "n_tokens": t, "routing": routing}
            # 133: the control's floor per cell (claim tie: the floor; its size per cell is the reading)
            points.append(kb.point(place, A, A2, labels=("delivered FlyDSL fused_moe (AKLR build)", "same sources, second build (load_dir)"),
                                   claim="tie", control=True, line=133, original=False))
            # 137: the paired comparison (delivered vs aiter) whose run-to-run spread is compared with one arm's
            points.append(kb.point(place, A, B, labels=("delivered FlyDSL fused_moe", "aiter fused_moe baseline"),
                                   claim=None, line=137, original=False))
            # 137: one arm's absolute reading per run (the per-run medians are read from the records)
            points.append(kb.value(place, A, what="delivered median us (per-run swing read across runs)", line=137))
            # 139: in-run drift of the control arm, last 4 rounds over first 4 rounds
            drift = 100.0 * (statistics.median(A[-4:]) / statistics.median(A[:4]) - 1.0)
            points.append(kb.value(place, [drift], what="drift pct, last 4 rounds over first 4 (delivered)",
                                   unit="pct", line=139))
            # 141: position inside a round: identical arms, reading taken first in the round vs not first
            first, later = [], []
            for index in range(ROUNDS):
                order = random.Random(f"0:{index}").sample(names, k=len(names))
                for x, y, nx, ny in ((A, A2, "delivered", "delivered_copy"), (A2, A, "delivered_copy", "delivered")):
                    if order[0] == nx and order.index(ny) > 0:
                        first.append(math.log(x[index] / y[index]))
            pos = 100.0 * (math.exp(statistics.fmean(first)) - 1.0) if first else 0.0
            points.append(kb.value(place, [pos], what="pct, identical arm read first in a round over read later",
                                   unit="pct", line=141, n_rounds=len(first)))
            # 141: batch order across back-to-back single-arm batches (one arm per batch, as A B / A B A)
            if routing == "balanced" and t in (512, 8192):
                b1 = kb._at_case(kb.time_arms(task, {"x": lambda: one.run(**call)}, rounds=ROUNDS)["x"], case)
                b2 = kb._at_case(kb.time_arms(task, {"x": lambda: two.run(**call)}, rounds=ROUNDS)["x"], case)
                b3 = kb._at_case(kb.time_arms(task, {"x": lambda: one.run(**call)}, rounds=ROUNDS)["x"], case)
                points.append(kb.point({**place, "batches": "A then A'"}, b1, b2,
                                       labels=("same kernel, batch run first", "same kernel, batch run second"),
                                       claim="a", line=141))
                points.append(kb.point({**place, "batches": "A' then A"}, b2, b3,
                                       labels=("same kernel, batch run second", "same kernel, batch run third"),
                                       claim="tie", line=141))
            del call, api
    return {"points": points, "notes": notes,
            "finding": "control floor, paired vs absolute spread, in-run drift and arm-position effect of the "
                       "delivered fused_moe on balanced and skewed routing, n_tokens 16/512/8192"}
