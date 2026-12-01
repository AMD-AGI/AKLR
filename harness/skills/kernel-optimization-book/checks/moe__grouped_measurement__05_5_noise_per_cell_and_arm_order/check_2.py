"""moe/grouped_measurement.md, section 5, lines 133 and 137 (E12, E13): the floor per cell, and one cell's absolute
reading against a paired difference, under changed tensor placement.

137 "Single cells swing more than aggregates. One wgrad cell moved +-2.5% run to run on identical code. Decide on
    paired differences, not on one cell's reading." (E13)
133 "The floor belongs to the cell ... a code-identical control arm read -0.02% on a balanced cell and +1.39% on a
    skewed cell" (E12)

Evidence is on gpt-oss training grouped GEMMs of a Turbo fork (not here). Measured on the delivered FlyDSL fused_moe
(model_dim 4096, 256 experts, top-1, inter_dim 512). Inside one process, before each reading a filler of 0, 1, 4 or
16 GiB is held and the call's tensors are allocated anew, so each filler is another placement of the same inputs
(the run-to-run variation a fresh process gives). Per placement: the delivered kernel's absolute time (value), the
delivered kernel against aiter's baseline (paired ratio), and the delivered kernel against a second build of the same
sources (control). Cells: n_tokens 512 skewed (every token to one of 16 hot experts) and 8192 balanced.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_measurement__05_5_noise_per_cell_and_arm_order", "page": "moe/grouped_measurement.md",
        "statements": [133, 137]}

IMPL = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim4096_n_experts256_topk1"
        "_inter_dim512/0406d4dde7c767c3.json")
CELLS = {512: "skewed", 8192: "balanced"}
FILLERS_GIB = [0, 1, 4, 16]
HOT = 16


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
    task = kb.Task(kb.schema_text(IMPL, workloads=[{"n_tokens": t} for t in CELLS]))
    one = kb.load_impl(IMPL)
    two = kb.load_dir(kb.unpack_impl(IMPL))
    base = task.contract.baseline.baseline
    points = []
    for case in task.cases:
        t = int(kb._case_axes(case)["n_tokens"])
        routing = CELLS[t]
        for gib in FILLERS_GIB:
            filler = torch.empty(gib << 30, dtype=torch.uint8, device="cuda") if gib else None
            call, api = task.kernel_call(case), task.api_call(case)
            if routing == "skewed":
                skew(call, api)
            ref = base(**api)
            ref = ref["out"] if not torch.is_tensor(ref) else ref
            one.run(**call); torch.cuda.synchronize()
            r, got = ref.double(), call["out"].double()
            if float(((got - r) ** 2).sum()) > 1e-2 * float((r * r).sum()):  # SNR under 20 dB: wrong
                raise RuntimeError(f"delivered kernel wrong at {case} {routing} filler {gib}")
            times = kb.time_arms(task, {"delivered": lambda: one.run(**call), "copy": lambda: two.run(**call),
                                        "baseline": lambda: base(**api)}, rounds=16)
            A, A2, B = (kb._at_case(times[n], case) for n in ("delivered", "copy", "baseline"))
            place = {"op": "fused_moe", "model_dim": 4096, "n_experts": 256, "topk": 1, "inter_dim": 512,
                     "n_tokens": t, "routing": routing, "filler_gib": gib}
            points.append(kb.point(place, A, A2, labels=("delivered FlyDSL fused_moe (AKLR build)",
                                                         "same sources, second build (load_dir)"),
                                   claim="tie", control=True, line=133))
            points.append(kb.point(place, A, B, labels=("delivered FlyDSL fused_moe", "aiter fused_moe baseline"),
                                   claim=None, line=137))
            points.append(kb.value(place, A, what="delivered median us at this placement", line=137))
            del call, api, filler
            torch.cuda.empty_cache()
    return {"points": points,
            "finding": "absolute time, paired ratio against aiter and control floor of the delivered fused_moe at "
                       "four placements (filler 0/1/4/16 GiB) on a skewed and a balanced cell"}
