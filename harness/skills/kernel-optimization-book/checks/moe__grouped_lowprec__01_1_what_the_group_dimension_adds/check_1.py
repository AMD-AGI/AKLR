"""moe/grouped_lowprec.md, section 1, line 49 (evidence E1):
"Quantization runs every call for activations and gradients. Weights quantize once per weight update, and every
call until the next update reuses them (the backward reuses the forward's); a benchmark that passes high-precision
weights re-quantizes them per call. (field, E1) Pre-quantizing weights took one fused MoE MLP forward from 4.28 to
3.47 ms; the backward did not change."

E1's kernel (Primus-Turbo fp8 grouped GEMM fwd/bwd, gpt-oss-20b H=I=2880, G=32) is not on this machine. The general
relation (re-quantizing high-precision weights inside every call costs time that pre-quantized weights do not) is
measured on delivered MXFP4 fused_moe kernels:
  arm "pre-quantized MXFP4 weights"  = the delivered kernel alone;
  arm "bf16 weights, MXFP4 quant per call" = aiter's HIP per-1x32 MXFP4 quantizer (with e8m0 scale shuffle) run on
      bf16 copies of w1 and w2 (same logical shapes), then the same delivered kernel. The kernel is fed the task's
      pre-quantized weights so its output is unchanged; the quantizer output is the same size and is discarded.
      The weight preshuffle (16x16) a real per-call path would also need is NOT included: the arm is a lower bound.
Axes: n_tokens (weight-read bound at small counts, compute bound at large), experts x weight bytes
(G=32 dim 4096 inter 4096: 3 GiB bf16 weights; 513 experts dim 4096 inter 512: 6 GiB bf16 weights).
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_lowprec__01_1_what_the_group_dimension_adds", "page": "moe/grouped_lowprec.md",
        "statements": [49]}

ROOT = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
K_G32 = ROOT + ("fused_moe_has_expert_mask_shuffled_16x16_model_dim4096_n_experts32_topk2_inter_dim4096_global_experts257/"
                "f177ca7a63aba628.json")
K_E513 = ROOT + "fused_moe_shuffled_16x16_model_dim4096_n_experts513_topk11_inter_dim512/657d1f53cca5f5d9.json"
SETS = [(K_G32, "G32_d4096_i4096_top2", [8, 512, 4096, 32768, 65536], 512),
        (K_E513, "E513_d4096_i512_top11", [16, 160], None)]

PRE = "pre-quantized MXFP4 weights, kernel only"
PER = "bf16 weights, MXFP4 quant per call + kernel"


def requant_arm(run, call):
    import torch
    from aiter.ops.quant import per_1x32_f4_quant_hip
    w1, w2 = call["w1"], call["w2"]
    # logical (unpacked) shapes: fp4x2 packs two values per byte in the last dim
    shapes = []
    for w in (w1, w2):
        e, n = w.shape[0], w.shape[1]
        k = w.shape[-1] * (2 if w.element_size() == 1 else 1)
        shapes.append((e * n, k))
    g = torch.Generator(device="cuda").manual_seed(0)
    bf = [torch.randn(s, dtype=torch.bfloat16, device="cuda", generator=g) for s in shapes]

    def arm():
        for x in bf:
            per_1x32_f4_quant_hip(x, shuffle=True)
        return run(**call)
    return arm


def run():
    points = []
    for path, tag, tokens, control_at in SETS:
        task = kb.Task(kb.schema_text(path, workloads=[{"n_tokens": t} for t in tokens]))
        kernel = kb.load_impl(path)
        for case in task.cases:
            t = int(kb._case_axes(case)["n_tokens"])
            acc = kb.accuracy(task, kernel.run, case)
            print(tag, case, "accuracy", acc, flush=True)
            call = task.kernel_call(case)
            pre = lambda call=call: kernel.run(**call)
            per = requant_arm(kernel.run, call)
            arms = {PRE: pre, PER: per}
            if t == control_at:
                arms[PRE + " (control copy)"] = lambda call=call: kernel.run(**call)
            times = kb.time_arms(task, arms)
            times = {k: kb._at_case(v, case) for k, v in times.items()}
            place = {"op": "fused_moe", "kernel": tag, "n_tokens": t}
            points.append(kb.point(place, times[PRE], times[PER], labels=(PRE, PER), claim="a", line=49,
                                   original=False, accuracy=acc))
            cost = kb._at_case([b - a for a, b in zip(times[PRE], times[PER])], case)
            points.append(kb.value(place, cost, what="added time of per-call MXFP4 quant of bf16 w1+w2 (paired rounds)",
                                   line=49))
            if t == control_at:
                points.append(kb.point(place, times[PRE], times[PRE + " (control copy)"],
                                       labels=(PRE, PRE + " (control copy)"), control=True, line=49))
            import statistics as st
            print(tag, t, {k: round(st.median(v), 1) for k, v in times.items()}, flush=True)
    return {"points": points,
            "finding": "re-quantizing bf16 weights to MXFP4 inside each call adds a fixed weight-sized cost; "
                       "see points for its share of the call per n_tokens"}
