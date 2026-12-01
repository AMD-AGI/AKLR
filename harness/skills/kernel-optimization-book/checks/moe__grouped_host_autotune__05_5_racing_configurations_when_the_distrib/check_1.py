"""moe/grouped_host_autotune.md, section 5 "Racing configurations when the distribution is unknown".

Line 127 (E6): "Race points are tokens per group, and they are not the deployment's. ... Check the lead at every
token count its predicate covers: a wgrad lead measured +1.47 / +0.27 / +0.78-0.98 / +0.95% at 1024 / 2048 / 4096 /
8192 tokens per group, while an NN lead lost at 1024."
Line 118: "A configuration that ties on a balanced load can separate under skew. ... An XCD remap that wins on a
balanced wgrad load and collapses under skew ... is exactly what a balanced-only race adopts."
Line 115: "A race on the first call's own data caches a choice made for that one distribution."

E6's kernel (Primus-Turbo's tensorwise fp8 grouped GEMM wgrad) is not on this machine. The general relations are
measured on a delivered grouped kernel that is: AKLR's FlyDSL fused MoE (MXFP4, 256 experts, top-1, model dim
4096, inter dim 512), whose host builder picks (BM, prefetch, stage-2 column groups) from a static table by row
count and remaps workgroups to XCDs in runs of _XC=16. moe_cfg/ is its source with two overrides (CFG: one
configuration at every row count; _XC: 1 = no remap). Arms give bitwise identical outputs (one writer per row).

Axes: tokens per expert (n_tokens / 256: 4 .. 256, across BM 32/64/128 and the 256-CU tile count), routing
(balanced as AKLR generates it vs skewed: 75% of tokens on 8 experts).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path

import kbcheck as kb

META = {"order": "moe__grouped_host_autotune__05_5_racing_configurations_when_the_distrib",
        "page": "moe/grouped_host_autotune.md", "statements": [127, 118, 115]}

HERE = Path(__file__).resolve().parent
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
            "fused_moe_shuffled_16x16_model_dim4096_n_experts256_topk1_inter_dim512/0406d4dde7c767c3.json")
TOKENS = [1024, 4096, 16384, 32768, 65536]
SKEWED = [4096, 16384, 32768, 65536]
CFGS = {"BM32 split16": (32, 1, 1, 16, 1), "BM64 split16": (64, 1, 1, 16, 1), "BM128 split4": (128, 1, 1, 4, 1)}


def variant(cfg, xc):
    mod = kb.load_dir(HERE / "moe_cfg")
    mod.CFG, mod._XC = cfg, xc
    return mod.run


def skew(ids, n_experts=256, hot=8, share=0.75, seed=0):
    import torch
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = ids.shape[0]
    new = torch.randint(0, n_experts, (n,) + tuple(ids.shape[1:]), generator=g)
    pick = torch.rand(n, generator=g) < share
    new[pick] = torch.randint(0, hot, (int(pick.sum()),) + tuple(ids.shape[1:]), generator=g)
    ids.copy_(new.to(ids.dtype).to(ids.device))


def run():
    import torch
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": t} for t in TOKENS]))
    points, notes = [], []
    arms = {name: variant(c, 16) for name, c in CFGS.items()}
    arms["table cfg, no XCD remap"] = variant(None, 1)      # the builder's own table, identity workgroup order
    arms["table cfg, XCD remap 16"] = variant(None, 16)     # the delivered kernel as it is
    for case in task.cases:
        rows = int(kb._case_axes(case)["n_tokens"])
        for routing in (["balanced", "skewed"] if rows in SKEWED else ["balanced"]):
            call = task.kernel_call(case)
            if routing == "skewed":
                skew(call["topk_ids"])
            counts = torch.bincount(call["topk_ids"].flatten().long(), minlength=256)
            outs = {}
            for name, fn in arms.items():
                call["out"].zero_()
                fn(**call)
                torch.cuda.synchronize()
                outs[name] = call["out"].clone()
            ref = outs["table cfg, XCD remap 16"]
            same = {name: bool(torch.equal(o, ref)) for name, o in outs.items()}
            if routing == "balanced":
                acc = kb.accuracy(task, arms["table cfg, XCD remap 16"], case)
                notes.append(f"{case}: delivered vs baseline {acc}")
            notes.append(f"{case} {routing}: rows/expert max {int(counts.max())} min {int(counts.min())}; "
                         f"bitwise equal to delivered: {same}")
            fns = {name: (lambda fn=fn: fn(**call)) for name, fn in arms.items()}
            fns["control copy"] = fns["table cfg, XCD remap 16"]
            t = kb.time_arms(task, fns)
            place = {"op": "fused_moe", "n_tokens": rows, "tokens_per_expert": rows // 256, "routing": routing,
                     "n_experts": 256, "topk": 1, "model_dim": 4096, "inter_dim": 512}
            points.append(kb.point(place, t["table cfg, XCD remap 16"], t["control copy"],
                                   labels=("table cfg, XCD remap 16", "control copy"), control=True, line=127))
            for name in ("BM64 split16", "BM128 split4"):
                points.append(kb.point(place, t["BM32 split16"], t[name], labels=("BM32 split16", name),
                                       claim=None, line=127))
            points.append(kb.point(place, t["BM64 split16"], t["BM128 split4"], labels=("BM64 split16", "BM128 split4"),
                                   claim=None, line=118))
            points.append(kb.point(place, t["table cfg, XCD remap 16"], t["table cfg, no XCD remap"],
                                   labels=("table cfg, XCD remap 16", "table cfg, no XCD remap"), claim=None,
                                   line=118))
    return {"points": points, "notes": notes,
            "finding": "BM32 beats BM128 by 15-22% at 4-16 tokens per expert and loses to BM64/BM128 by 13-27% at 64-256; "
                       "BM128 vs BM64 changes sign between balanced and skewed routing at 128 tokens per expert; "
                       "the XCD remap wins 3-47% balanced and shrinks to a tie or a few % under skew, never losing"}


if __name__ == "__main__":
    import json
    r = run()
    print("\n".join(r["notes"]))
    for p in r["points"]:
        print(p["place"]["n_tokens"], p["place"]["routing"], p["labels"], round(p["a_median"], 1),
              round(p["b_median"], 1), round(p["gap_pct"], 2), p["winner"])
