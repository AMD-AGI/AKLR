"""moe/few_tokens.md, Counter-signals.

line 150 (E8, E11): "A sort node that is already one small kernel. ... It paid once stage 1 loaded and quantized just its
block's live rows: in the kernel built for 8-32 tokens, 6.6-10.2% less time at 8-16 tokens and 4.9-5.0% at 24-32 than
with its 4.6-5.0 us prelude kernel"
line 156 (E10): "A wide stage 1. On an a8w4 MoE with 112 of 896 experts local and inter 3072 ... the fold lost: 80.7
against 45.7 us at 8 tokens"

Arms (the delivered SiTUv2 fp8 x MXFP4 kernel built for 8-32 tokens, and two one-line changes of it kept here):
  fold     the delivered kernel; at inter <= 512 and tokens <= 32 stage 1 rebuilds the sort, quantizes the block's live
           rows into LDS and zeroes out; stage 2 at 16 routes per block. At inter > 512 it runs the prelude.
  prelude/ the same kernel with the fold switched off: one prelude kernel (sort, quant, scale scatter, zeroing), the
           unfolded stage 1, stage 2 at 32 rows per block.
  foldwide/ the same kernel with the fold switched on at every inter.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import kb, SITU, situ_task, pair_snr

META = {"order": "moe__few_tokens__05_counter_signals", "page": "moe/few_tokens.md", "statements": [150, 156]}

# (n_experts, inter, topk, tokens, line). E10's 112 local of 896 experts at top-16 sends ~2 routes per token to this
# rank; the fold path needs no expert mask, so top-2 over 112 experts stands in for that load (16 routes at 8 tokens)
PLACES = [(896, 384, 16, (4, 8, 16, 32), 150), (896, 768, 16, (8,), 156), (896, 1536, 16, (8,), 156),
          (112, 3072, 16, (8, 32), 156), (112, 3072, 2, (8, 32), 156)]


def run():
    fold = kb.load_impl(SITU)
    prelude = kb.load_dir(os.path.join(HERE, "prelude"))
    foldwide = kb.load_dir(os.path.join(HERE, "foldwide"))
    points, notes = [], []
    for experts, inter, topk, tokens, line in PLACES:
        task = situ_task(tokens, experts, inter, topk)
        if inter <= 512:
            arms = {"fold: sort+live-row quant in stage 1, stage 2 16 routes/block": fold.run,
                    "prelude kernel + unfolded stage 1, stage 2 32 rows/block": prelude.run}
        else:
            arms = {"fold: sort+live-row quant in stage 1, stage 2 16 routes/block": foldwide.run,
                    "prelude kernel + unfolded stage 1, stage 2 32 rows/block": fold.run}
        la, lb = list(arms)
        for case in task.cases:
            t = int(case.split("=")[1])
            snr = pair_snr(task, case, arms[lb], arms[la])
            notes.append(f"{experts}/{inter}/top{topk}/{case}: fold vs prelude SNR {snr:.1f} dB")
            if snr < 30:
                raise RuntimeError(f"arms disagree at {experts}/{inter}/{case}: {snr:.1f} dB")
            times = kb.time_kernels(task, case, arms, baseline=False)
            place = {"op": "fused_moe", "n_experts": experts, "inter_dim": inter, "model_dim": 3584, "topk": topk,
                     "n_tokens": t}
            points.append(kb.point(place, times[la], times[lb], labels=(la, lb),
                                   claim="a" if line == 150 else "b",
                                   original=(line == 150 and 8 <= t <= 32) or (experts == 112 and topk == 2 and t == 8),
                                   line=line))
            if experts == 896 and inter == 384 and t == 8:
                c = kb.time_kernels(task, case, {"fold": fold.run, "fold again": fold.run})
                points.append(kb.point(place, c["fold"], c["fold again"], labels=("fold", "fold again"),
                                       control=True, line=150))
    return {"points": points, "finding": "; ".join(notes)}
