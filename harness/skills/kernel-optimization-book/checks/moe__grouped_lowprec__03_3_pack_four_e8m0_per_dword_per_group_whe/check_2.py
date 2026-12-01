"""moe/grouped_lowprec.md §3, line 101 (E11), the other side of its boundary: "Pack where the scale loads are
exposed." Check 1 measures the scale tax where the scales are prefetched one K step ahead; this check builds the
exposed case on the same kernel and measures the tax there.

Kernel: the delivered MXFP4 (a8w4) expert-parallel fused MoE (aiter's FlyDSL 2-stage GEMMs, 64x128x256 tiles, E8M0
scales packed four per dword, 2 m x 2 k). Arms, all stage-2 (down GEMM) variants of the same sources:
  - "scales prefetched one K step ahead": the delivered sources unchanged;
  - "scales loaded at use": each K step's A/B scale loads issued right before that step's MFMAs, after the next
    tile's B loads (they share vmcnt, so the wait for the scales also waits for the B prefetch); accurate;
  - "scales at use, k0 scales probe": the same with every step loading the start tile's scales (wrong by design):
    its saving against "scales loaded at use" is the scale tax when exposed.
Axis: n_tokens (routes per local expert n_tokens*6/256, from <1 to 768 = 12 m-blocks).
"""
import os
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_lowprec__03_3_pack_four_e8m0_per_dword_per_group_whe",
        "page": "moe/grouped_lowprec.md", "statements": [101]}

TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_interleave_has_expert_mask_has_num_local_"
            "tokens_has_swiglu_limit_gate_up_interleaved_model_dim4096_n_experts32_topk6_inter_dim2048_global_experts256/"
            "bf632f3d14712f5c.json")
HERE = os.path.dirname(os.path.abspath(__file__))
TOKENS = [int(t) for t in os.environ.get("KB_TOKENS", "16,256,2048,8192,32768").split(",")]
PRE, USE, PROBE = ("scales prefetched one K step ahead", "scales loaded at use", "scales at use, k0 scales probe")


def run():
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": t} for t in TOKENS]))
    ref = kb.load_dir(os.path.join(HERE, "ref"))
    use = kb.load_dir(os.path.join(HERE, "s2exp"))
    probe = kb.load_dir(os.path.join(HERE, "s2expk0"))
    points, notes = [], []
    for case in task.cases:
        t = int(kb._case_axes(case)["n_tokens"])
        acc = {lab: kb.accuracy(task, k.run, case)["out"]["snr_db"] for lab, k in ((PRE, ref), (USE, use), (PROBE, probe))}
        print(case, acc, flush=True)
        notes.append(f"{case} SNR dB " + ", ".join(f"{k}: {v:.1f}" for k, v in acc.items()))
        # the variant must be as accurate as the delivered kernel (same sum order, so within 0.5 dB)
        assert acc[USE] > acc[PRE] - 0.5, (case, acc)
        times = kb.time_kernels(task, case, {PRE: ref.run, PRE + ", control": ref.run, USE: use.run, PROBE: probe.run})
        place = {"op": "fused_moe", "n_tokens": t, "model_dim": 4096, "inter_dim": 2048, "n_experts": 32,
                 "topk": 6, "global_experts": 256, "quant": "a8w4 mxfp4", "routes_per_local_expert": t * 6 / 256}
        points.append(kb.point(place, times[PRE], times[PRE + ", control"], labels=(PRE, PRE + ", control"),
                               control=True, line=101))
        # exposing the scale loads costs time (the premise of "pack where they are exposed")
        points.append(kb.point(place, times[PRE], times[USE], labels=(PRE, USE), claim="a", line=101))
        # where exposed, the scale tax is not zero: the probe is faster
        points.append(kb.point(place, times[PROBE], times[USE], labels=(PROBE, USE), claim="a", line=101))
    return {"points": points, "finding": "; ".join(notes)}
