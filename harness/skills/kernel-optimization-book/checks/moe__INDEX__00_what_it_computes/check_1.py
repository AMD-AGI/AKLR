"""moe/INDEX.md, What it computes, line 41 (unmarked, no evidence):

"Weights are fp4 e2m1 with one E8M0 scale per 1 x 32 ... The activations are quantized to MXFP4 (4 bits an element)
or to fp8 (8 bits, SiTUv2 only); gate mode interleave keeps bf16 activations, and so does swiglu below 256 tokens."

What this check reads: which activation precision the output of aiter's fused_moe (as AKLR's baseline calls it) and of
delivered FlyDSL kernels actually carries. On the same inputs it computes the contract's reference three times, with
the activations of both stages kept bf16, rounded to MXFP8 (e4m3, e8m0 per 1 x 32) or to MXFP4, and reports the
output SNR (dB) of each arm against each. The reference whose SNR is highest by a wide margin is the precision the arm
computes at. Places: gate_mode interleave (silu, gate-up-interleaved weights) at 16 and 256 tokens; gpt-oss swiglu
on 16x16-preshuffled weights at 128, 248, 256 and 512 tokens; interleave at model_dim 7168 inter 384 at 1 and 64;
SiTUv2 also at 64 tokens (aiter's GPTOSS_SWIGLU_MXFP4_BF16_BOUND = 256);
SiTUv2 act_quant 8 at 16 tokens; plain silu on preshuffled weights at 64 tokens. Plus one timing control.
"""
import sys; sys.path.insert(0, "/exp")
import math

import kbcheck as kb

META = {"order": "moe__INDEX__00_what_it_computes", "page": "moe/INDEX.md", "statements": [41]}
LINE = 41
IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
INTERLEAVE = IMPLS + ("fused_moe_interleave_has_swiglu_limit_gate_up_interleaved_model_dim4096_n_experts256_topk6_"
                      "inter_dim512/972c3bd59239eaf2.json")
SWIGLU_SMALL = IMPLS + ("fused_moe_swiglu_has_swiglu_limit_shuffled_16x16_model_dim6144_n_experts128_topk4_"
                        "inter_dim768/849f0d9039a24c9f.json")       # delivered for n_tokens 1..248
SWIGLU_LARGE = IMPLS + ("fused_moe_swiglu_has_swiglu_limit_shuffled_16x16_model_dim6144_n_experts128_topk4_"
                        "inter_dim768/727df7871700d649.json")       # delivered for n_tokens 256..32768
SITUV2 = IMPLS + ("fused_moe_situv2_act_quant8_gate_up_interleaved_model_dim3584_n_experts896_topk16_"
                  "inter_dim384/b170772dab5a90d6.json")
INTERLEAVE_7168 = IMPLS + ("fused_moe_interleave_has_swiglu_limit_gate_up_interleaved_model_dim7168_n_experts384_topk6_"
                           "inter_dim384/15ab9c1502094957.json")
SITUV2_64 = IMPLS + ("fused_moe_situv2_act_quant8_gate_up_interleaved_model_dim3584_n_experts896_topk16_"
                     "inter_dim384/d4c3f76fbb578b0e.json")
SILU = IMPLS + "fused_moe_shuffled_16x16_model_dim4096_n_experts513_topk11_inter_dim256/64140271ffced1da.json"

# (template, kernel, n_tokens list, what the page says the activations are, per n_tokens)
PLACES = [
    (INTERLEAVE, INTERLEAVE, [16, 256], lambda m: "bf16"),
    (SWIGLU_SMALL, SWIGLU_SMALL, [128, 248], lambda m: "bf16"),
    # 727df787 (delivered for 256..32768) carries no source: the 1..248 kernel is run past its range instead
    (SWIGLU_SMALL, SWIGLU_SMALL, [256, 512], lambda m: "mxfp4"),
    (INTERLEAVE_7168, INTERLEAVE_7168, [1, 64], lambda m: "bf16"),
    (SITUV2, SITUV2, [16], lambda m: "mxfp8"),
    (SITUV2_64, SITUV2_64, [64], lambda m: "mxfp8"),
    (SILU, SILU, [64], lambda m: "mxfp4"),
]
# how the reference is asked for each precision: its quantize choice reads gate_mode, activation and act_quant only
# (w1 arrives row-major [gate | up] whatever the layout), so these overrides change nothing else
PRECISIONS = {"bf16": {"gate_mode": "interleave"},
              "mxfp8": {"gate_mode": "separated", "act_quant": 8},
              "mxfp4": {"gate_mode": "separated", "act_quant": 4}}


def _task(template, ms):
    """kb.schema_text with each workload keeping the template's scalars (swiglu_limit, beta, linear_beta), which
    kb.schema_text drops: the same narrowing, done here"""
    import json
    from pathlib import Path
    raw = json.loads(Path(template).read_text())
    scalars = raw["workloads"][0].get("scalars", {})
    raw["workloads"] = [{"axes": {"n_tokens": m}, **({"scalars": dict(scalars)} if scalars else {})} for m in ms]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return kb.Task(contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text())


def _snr(got, want):
    a, b = got.double().flatten(), want.double().flatten()
    noise = float(((a - b) ** 2).sum())
    return math.inf if noise == 0 else 10 * math.log10(float((b * b).sum()) / noise)


def _references(task, case, rm, call):
    import torch
    rm = {**{k: v for k, v in call.items() if not isinstance(v, torch.Tensor) and k not in rm}, **rm}
    ref = task.contract.reference
    outs = {}
    for name, over in PRECISIONS.items():
        args = dict(rm)
        args.update({k: v for k, v in over.items() if k in ("gate_mode", "act_quant")})
        if name != "bf16" and args.get("activation") == "swiglu":
            # the reference keeps swiglu bf16 below 256 rows whatever gate_mode says: quantize explicitly
            from aklr.plugins.aiter.provider.fused_moe import reference as R
            saved = R.SWIGLU_BF16_ROWS
            R.SWIGLU_BF16_ROWS = 0
            try:
                outs[name] = ref.reference(**args)["out"]
            finally:
                R.SWIGLU_BF16_ROWS = saved
        else:
            outs[name] = ref.reference(**args)["out"]
        torch.cuda.synchronize()
    return outs


def run():
    import torch
    points, readings = [], []
    for template, impl, ms, page_says in PLACES:
        task = _task(template, ms)
        kernel = kb.load_impl(impl)
        for case in task.cases:
            m = int(case.split("n_tokens=")[1].split(",")[0])
            request = task.requests[case]
            with kb.card():
                rm = request.draw("trial 0", task.device)
                call = request.assemble_call(rm, task.device)
                refs = _references(task, case, rm, call)
                base = task.contract.baseline.baseline(**call)["out"]
                kcall = {k: call[k] for k in task.schema.kernel_call_keys if k in call}
                kcall["out"] = torch.empty_like(base)
                try:
                    returned = kernel.run(**kcall)
                    torch.cuda.synchronize()
                except Exception as e:  # a kernel run past its delivered range may refuse the shape
                    print(f"{case} delivered kernel failed: {type(e).__name__}: {e}", flush=True)
                    returned, kcall["out"] = None, None
            kout = kcall["out"] if not isinstance(returned, dict) or "out" not in returned else returned["out"]
            attrs = {k: call.get(k) for k in ("activation", "gate_mode", "act_quant", "swiglu_limit")}
            arms = [("aiter baseline", base)] + ([("delivered " + impl.split("/")[-1][:8], kout)] if kout is not None
                                                 else [])
            for arm, out in arms:
                snrs = {p: _snr(out, r) for p, r in refs.items()}
                best = max(snrs, key=snrs.get)
                place = {"op": "fused_moe", "n_tokens": m, "model_dim": int(rm["hidden_states"].shape[1]),
                         "inter_dim": int(rm["w1"].shape[1] // 2),
                         **attrs, "arm": arm}
                for p, s in snrs.items():
                    points.append(kb.value(place, kb._at_case([s], case), what=f"output SNR vs reference with {p} "
                                           f"activations", unit="dB", line=LINE, precision=p))
                readings.append(f"{case} {attrs} {arm}: " + ", ".join(f"{p} {s:.1f} dB" for p, s in snrs.items())
                                + f" -> closest {best} (page says {page_says(m)})")
                print(readings[-1], flush=True)
    # the ruler's floor: one delivered kernel under two labels, swiglu at 128 tokens
    task = _task(SWIGLU_SMALL, [128])
    case = task.cases[0]
    kernel = kb.load_impl(SWIGLU_SMALL)
    times = kb.time_kernels(task, case, {"A": kernel.run, "B": kernel.run})
    points.append(kb.point({"op": "fused_moe", "n_tokens": 128, "activation": "swiglu"}, times["A"], times["B"],
                           labels=("delivered swiglu kernel", "same kernel again"), control=True, line=LINE))
    return {"points": points, "readings": readings,
            "finding": "per place, which activation precision (bf16, MXFP8, MXFP4) the baseline's and the delivered "
                       "kernel's output is closest to; see readings"}
