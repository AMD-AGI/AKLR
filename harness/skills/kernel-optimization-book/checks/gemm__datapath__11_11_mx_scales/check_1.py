"""gemm/datapath.md §11 MX scales.

Line 330 (E28, E27): "Pack four E8M0 bytes per dword. [...] In a dense per-K loop that already prefetched its scales
one step ahead, a probe that reused the k = 0 scales put the scale cost at about 0, so packing had nothing to recover
there. Where the scale loads were exposed, on a grouped GEMM's variable-K wgrad, going from 1 to 4 bytes per dword
cut VMEM instructions by 14% and gained 5-8%."
Line 336 (unmarked): "A wrong `op_sel` silently scales by another K block's exponent. Probes with `randn`-derived
scales cannot see it, because all exponents are similar. Use random exponents in the correctness probe."

Neither evidence kernel (Turbo MXFP8 dense GEMM, gpt-oss MXFP8 grouped wgrad) is on this machine, and no kernel here
has a 1-vs-4-bytes-per-dword scale switch. The E28 relation (scale cost with the scales prefetched one K tile ahead
~ 0) is measured on the one FlyDSL MX GEMM here with a scale-prefetch switch: stage 2 of the delivered EP a8w4 SiTUv2
fused MoE d536d92628851ec1 (A = MXFP8 route rows, B = MXFP4 W2, K = inter_dim; scales packed 4 E8M0 per dword).
Arms, all on the same captured stage-2 launch:
  ./ep          A scales loaded one K tile ahead (delivered, g2_ascale_pf=True)
  ./ep          A scales loaded at the K step (g2_ascale_pf=False)
  ./ep_reuse0   E28's probe: A scales of K tile 0 loaded once, reused at every K tile (wrong result, timing only)
The probe's time is the kernel without A-scale traffic; prefetched/probe is the prefetched scale cost (E28),
at-step/probe the cost of exposed scale loads (the E27 premise).

Line 336: the probe uses another K block's exponent everywhere, which is what a wrong op_sel does. Its SNR against
the delivered kernel is read on the task's own (quantizer-derived) scales and on the same tensors with the A-scale
bytes replaced by uniform random exponents 117..137.

Ruler: one delivered call runs with mxfp4_moe_gemm2 intercepted to keep its arguments; each arm replays that stage-2
launch (kbcheck.time_arms: CUDA graph, cache flushed). The atomic epilogue adds into `out` on each replay; the work
does not change. Gates: delivered whole call vs aiter baseline (inter 3072); at-step vs prefetched >= 40 dB.
Axes: tokens (M blocks per expert), K tiles (inter 3072: 12/24; inter 384: 3), stage-2 tile (BM/BN/BK).
"""
import json
import math
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = os.path.dirname(os.path.abspath(__file__))
EP = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_situv2_has_expert_mask_act_quant8_gate_up_"
      "interleaved_model_dim3584_n_experts112_topk16_inter_dim3072_global_experts896/d536d92628851ec1.json")

META = {"order": "gemm__datapath__11_11_mx_scales", "page": "gemm/datapath.md", "statements": [330, 336]}

_MOD = {}


def module(name):
    if name not in _MOD:
        _MOD[name] = kb.load_dir(os.path.join(HERE, name))
    return _MOD[name]


def task(tokens, inter):
    raw = json.loads(open(EP).read())
    scalars = raw["workloads"][0].get("scalars", {})
    raw["axes"]["inter_dim"]["value"] = inter
    raw["axes"]["gate_up_rows"]["value"] = 2 * inter
    raw["axes"]["inter_blocks"]["value"] = inter // 32
    raw["workloads"] = [{"axes": {"n_tokens": t}, "scalars": dict(scalars)} for t in tokens]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return kb.Task(contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text())


def delivered_run(**kw):
    mod = module("ep")
    x, w1 = kw["hidden_states"], kw["w1"]
    plan = mod._plan(x.shape[0], w1.shape[1] // 2)
    return mod.forward(x, w1, kw["w2"], kw["topk_weights"], kw["topk_ids"], kw["w1_scale"], kw["w2_scale"],
                       kw["expert_mask"], kw["beta"], kw["linear_beta"], kw["out"], plan)


def stage2_call(t, case):
    import torch

    mod = module("ep")
    real = mod.mxfp4_moe_gemm2
    got = {}

    def grab(**kw):
        got.update(kw)
        return real(**kw)

    mod.mxfp4_moe_gemm2 = grab
    try:
        delivered_run(**t.kernel_call(case))
        torch.cuda.synchronize()
    finally:
        mod.mxfp4_moe_gemm2 = real
    return real, got


def snr(ref, x):
    noise = float(((x - ref) ** 2).sum())
    return math.inf if noise == 0 else 10 * math.log10(float((ref ** 2).sum()) / noise)


def outputs(kw, fns):
    import torch

    res = []
    for fn in fns:
        for _ in range(2):
            kw["out"].zero_()
            fn(**kw)
            torch.cuda.synchronize()
        res.append(kw["out"].double().clone())
    return res


PLACES = {3072: [8, 32, 893, 2732], 384: [893]}
PF = "MX GEMM, A scales prefetched one K tile ahead"
STEP = "MX GEMM, A scales loaded at the K step"
PROBE = "MX GEMM, A scales of K tile 0 reused (no A-scale loads, probe)"


def run():
    import torch

    points = []
    probe_mod = module("ep_reuse0")
    for inter, tokens in PLACES.items():
        t = task(tokens, inter)
        for case in t.cases:
            n = int(case.split("=")[1])
            acc = kb.accuracy(t, delivered_run, case)["out"]["snr_db"] if inter == 3072 else float("nan")
            real, kw = stage2_call(t, case)
            assert kw["epilog"] == "atomic" and kw["a_dtype"] != "fp4", (kw["epilog"], kw["a_dtype"])
            probe = probe_mod.mxfp4_moe_gemm2
            kt = -(-inter // kw["BK"])
            f_pf = lambda **k: real(**dict(k, g2_ascale_pf=True))
            f_step = lambda **k: real(**dict(k, g2_ascale_pf=False))
            f_probe = lambda **k: probe(**dict(k, g2_ascale_pf=True))
            o_pf, o_step, o_probe = outputs(kw, (f_pf, f_step, f_probe))
            s_step, s_probe = snr(o_pf, o_step), snr(o_pf, o_probe)
            print(f"inter {inter} {case}: whole call vs baseline {acc:.1f} dB; stage 2 BM{kw['BM']} BN{kw['BN']} "
                  f"BK{kw['BK']} KT{kt} a={kw['a_dtype']}; at-step vs pf {s_step:.1f} dB; probe vs pf "
                  f"{s_probe:.1f} dB", flush=True)
            if not (bool(torch.isfinite(o_step).all()) and s_step >= 40.0):
                raise AssertionError(f"at-step stage 2 wrong at inter {inter} {case}: {s_step:.1f} dB")
            place = {"op": "fused_moe.stage2", "a_dtype": "mxfp8", "b_dtype": "mxfp4", "model_dim": 3584,
                     "n_experts": 112, "global_experts": 896, "topk": 16, "inter_dim": inter, "n_tokens": n,
                     "stage2_BM": kw["BM"], "stage2_BN": kw["BN"], "stage2_BK": kw["BK"], "k_tiles": kt}
            # line 336: a wrong K block's exponent, seen on quantizer-derived scales vs random exponents
            if kt > 1:
                sc = kw["inter_sorted_shuffled_scale"]
                saved = sc.clone()
                raw8 = sc.view(torch.uint8)
                vals = raw8.float()
                print(f"  A-scale bytes: min {int(vals.min())} max {int(vals.max())} std {float(vals.std()):.2f}",
                      flush=True)
                points.append(kb.value(dict(place, a_scales="from quantizer (task inputs)"), [s_probe],
                                       what="SNR dB of a kernel using K tile 0's A exponents at every K tile, "
                                            "against the delivered kernel", claimed=None, unit="dB", line=336))
                torch.manual_seed(0)
                raw8.copy_(torch.randint(117, 138, raw8.shape, dtype=torch.uint8, device=raw8.device))
                r_pf, r_probe = outputs(kw, (f_pf, f_probe))
                s_rand = snr(r_pf, r_probe)
                sc.copy_(saved)
                print(f"  random exponents 117..137: probe vs pf {s_rand:.1f} dB", flush=True)
                points.append(kb.value(dict(place, a_scales="uniform random exponents 117..137"), [s_rand],
                                       what="SNR dB of a kernel using K tile 0's A exponents at every K tile, "
                                            "against the delivered kernel", claimed=None, unit="dB", line=336))
            del o_pf, o_step, o_probe
            arms = {"pf": lambda: f_pf(**kw), "step": lambda: f_step(**kw), "probe": lambda: f_probe(**kw)}
            control = inter == 3072 and n == 893
            if control:
                arms["pf#2"] = arms["pf"]
            times = kb.time_arms(t, arms)
            # E28: with prefetch the scale cost is ~0 -> prefetched vs probe is a tie
            points.append(kb.point(place, times["pf"], times["probe"], labels=(PF, PROBE),
                                   claim="tie", original=False, line=330))
            # premise of E27: exposed scale loads cost time -> the probe beats the at-step arm
            points.append(kb.point(place, times["probe"], times["step"], labels=(PROBE, STEP),
                                   claim="a", original=False, line=330))
            if control:
                points.append(kb.point(place, times["pf"], times["pf#2"], labels=(PF, PF + ", again"),
                                       control=True, line=330))
    return {"points": points,
            "finding": "MXFP8xMXFP4 stage-2 GEMM: time with A scales prefetched one K tile ahead / loaded at the "
                       "step vs a probe with no A-scale loads; and the SNR a wrong K block's exponent leaves on "
                       "quantizer-derived vs random exponents"}
