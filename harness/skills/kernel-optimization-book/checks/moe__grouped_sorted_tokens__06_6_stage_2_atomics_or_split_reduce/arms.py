"""Arms of the stage-2 epilogue on the delivered SiTUv2 fused MoE kernels (copies under ./tp and ./ep, unchanged):
the delivered plan, with only stage 2's epilogue swapped. Everything else (sort, stage 1, stage-2 tile) is held."""
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = os.path.dirname(os.path.abspath(__file__))
B = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
TP = B + "fused_moe_situv2_act_quant8_gate_up_interleaved_model_dim3584_n_experts896_topk16_inter_dim384/a4476f79f5fc47c8.json"
EP = B + ("fused_moe_situv2_has_expert_mask_act_quant8_gate_up_interleaved_model_dim3584_n_experts112_topk16_"
          "inter_dim3072_global_experts896/4d6d7e107e66684a.json")

_MODS = {}


def module(kind):
    if kind not in _MODS:
        _MODS[kind] = kb.load_dir(os.path.join(HERE, kind))
    return _MODS[kind]


def stage2(mod, s2, epilog):
    """The delivered stage-2 dict with the epilogue set: 'atomic', 'reduce' (bf16 route rows + moe_reduce) or
    'fp8' (MXFP8 route rows, weight applied in the reduce). The tile and other knobs stay."""
    s2 = dict(s2)
    if epilog.endswith("_plain") or epilog in ("reduce", "fp8"):
        # the EP plan's atomic-only knobs (k-split of tiles, epilogue form, lanes) do not take the reduce path:
        # the plain arms drop them in both epilogues
        if "tsplit" in s2:
            s2.update(tsplit=(1, 0), epf=0, lanes=0)
        epilog = epilog.replace("_plain", "")
    if epilog == "atomic":
        s2.update(epilog="atomic", fp8_route=False)
    elif epilog == "reduce":
        s2.update(epilog="reduce", fp8_route=False)
    else:
        s2.update(epilog="reduce", fp8_route=True)
    return s2


# one plan for every shape: the EP kernel's own plan above 4096 tokens (64-row sort unit, stage 1 64x128x256, stage 2
# 64x256x128, no spatial partition, no tile K-split); the tuned TP plans' sources leave rows unwritten with
# stage 2 swapped at 9397 tokens, the EP sources do not
GENERIC = (64, {"tile_m": 64, "tile_n": 128, "tile_k": 256, "waves_per_eu": 4, "b_nt": 0, "xcd_swizzle": 0},
           {"kind": "layout", "BM": 64, "BN": 256, "BK": 128, "epilog": "atomic", "use_nt": False, "SBM": 64,
            "spart": None, "fp8_route": False, "epf": 0, "lanes": 0, "tsplit": (1, 0)})


def make_run(kind, epilog=None):
    """A ``run`` of the delivered kernel ``kind`` ('tp2' or 'ep' sources; 'gen': the EP sources on the GENERIC plan)
    with stage 2's epilogue forced."""
    mod = module("ep" if kind == "gen" else kind)

    def run(**kw):
        x, w1 = kw["hidden_states"], kw["w1"]
        if kind == "gen":
            block_m, s1, s2 = GENERIC
        else:
            block_m, s1, s2 = mod._plan(x.shape[0], w1.shape[1] // 2)
        if epilog is not None:
            s2 = stage2(mod, s2, epilog)
        return mod.forward(x, w1, kw["w2"], kw["topk_weights"], kw["topk_ids"], kw["w1_scale"], kw["w2_scale"],
                           kw["expert_mask"], kw["beta"], kw["linear_beta"], kw["out"], (block_m, s1, s2))

    return run


def delivered_epilog(kind, tokens, inter):
    s2 = module(kind)._plan(tokens, inter)[2]
    return "fp8" if s2["epilog"] == "reduce" and s2.get("fp8_route") else s2["epilog"]


def task(template, tokens, axes=None):
    """The op's task at these token counts (and constant axes), with the template's SiTUv2 scalars, which
    ``kb.schema_text`` does not carry over: its steps, with the scalars kept in each workload."""
    import json

    raw = json.loads(open(template).read())
    scalars = raw["workloads"][0].get("scalars", {})
    for name, value in (axes or {}).items():
        raw["axes"][name]["value"] = value
    raw["workloads"] = [{"axes": {"n_tokens": t}, "scalars": dict(scalars)} for t in tokens]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return kb.Task(contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text())


LABELS = {
    "atomic": "atomic bf16 stage 2 (delivered knobs)",
    "atomic_plain": "atomic bf16 stage 2 (plain knobs)",
    "reduce": "bf16 route rows + moe_reduce",
    "fp8": "MXFP8 route rows + moe_reduce",
}
SNR_FLOOR = 25.0  # dB; the MXFP8-row arm, delivered at TP >= 2732 tokens, reads ~31 against the bf16 forms


def label(kind, epilog):
    """An arm's name: its stage-2 form, and for TP whose delivered sources the plan comes from."""
    name = LABELS[epilog] if epilog else {"ep": LABELS["atomic"], "tp2": "delivered plan"}[kind]
    return name + {"tp2": ", a4476f79 plan", "gen": ", one generic plan (EP sources)"}.get(kind, "")


def outputs(task, case, runs):
    """Each run's ``out`` on one set of the case's inputs (the same tensors for every run), as float64 on the GPU."""
    import torch

    with kb.card():
        call = task.kernel_call(case)
        got = {}
        for name, r in runs.items():
            for _ in range(2):  # the second call: a first call of an arm has read below its later calls
                call["out"].fill_(float("nan"))
                r(**call)
                torch.cuda.synchronize()
            got[name] = call["out"].double().clone()
    return got


def snr(a, b):
    """SNR of ``a`` against ``b`` in dB; -inf when ``a`` has any non-finite value (a row left unwritten)."""
    import math

    import torch

    if not bool(torch.isfinite(a).all()):
        return -math.inf
    noise = float(((a - b) ** 2).sum())
    return math.inf if noise == 0 else 10 * math.log10(float((b * b).sum()) / noise)


def race(task, case, arms_, place, pairs, *, line, original=False, control=None, baseline_gate=False):
    """``arms_`` maps a key to (kind, epilog); the first is the reference. Accuracy gate, one ``time_kernels``
    call over the arms, then a point per (a, b, claim) in ``pairs``.

    The gate: every arm against the reference arm's output on the same inputs, all rows finite and SNR >=
    SNR_FLOOR, and with ``baseline_gate`` (the EP kernel) also against AKLR's baseline. The TP kernels read about
    -3 dB against this stack's baseline at their own workloads, delivered plans included, so for them the gate is
    agreement with the delivered kernel."""
    runs = {k: make_run(kind, e) for k, (kind, e) in arms_.items()}
    got = outputs(task, case, runs)
    ref = next(iter(runs))
    for k, (kind, e) in arms_.items():
        own = snr(got[k], got[ref])
        base = kb.accuracy(task, runs[k], case)["out"]["snr_db"] if baseline_gate else None
        print(case, k, f"SNR against {ref} {own:.1f} dB, against the baseline {base}", flush=True)
        if k != ref and not own >= SNR_FLOOR or (base is not None and not base >= SNR_FLOOR):
            raise AssertionError(f"{k} at {case}: SNR {own:.1f} / {base} dB under {SNR_FLOOR}")
    del got
    if control:
        runs[control + "#2"] = runs[control]
    times = kb.time_kernels(task, case, runs)
    points = []
    for a, b, claim in pairs:
        points.append(kb.point(place, times[a], times[b], labels=(label(*arms_[a]), label(*arms_[b])), claim=claim,
                               original=original, line=line))
    if control:
        points.append(kb.point(place, times[control], times[control + "#2"],
                               labels=(label(*arms_[control]), label(*arms_[control]) + ", again"), control=True,
                               line=line))
    return points
