"""moe/grouped_sorted_tokens.md §8 "Measuring at a few tokens per call".

line 296: "Cover several batch sizes, from a few tokens (single M-block per expert, non-temporal B) to above
`experts · tile-M / top-k` tokens (over tile-M rows per expert: repeated blocks, cached B); the policy flips between
them. Total M-blocks >= experts already holds at one block per expert, where (E34) cached B cost a stage 2 ~15%. At
three to five blocks per expert non-temporal weights lost: the call took 26% longer with W1 non-temporal in stage 1
and 6-9% longer with W2 non-temporal in stage 2 (E41)."
line 292: "(E18) ... ~0.2% in-batch noise, but identical code drifted 0.3-0.4% between batches. Decide on interleaved
pairs within one batch ... (E35) Unchanged code also moved 9% within one session ..."  -> the controls below (same
arm under two labels, in-batch floor) and the per-run medians of the delivered arm (cross-process drift).

Original place: fused MoE SiTUv2 (fp8 act x MXFP4 weights, model dim 3584, inter 3072, top-16, 112 of 896 experts
local), the delivered AKLR kernels of that shape. Each arm is the delivered kernel's own plan with ONE knob changed:
stage-1 W1 buffer-load cache modifier (`b_nt`: 0 cached, 2 non-temporal) or stage-2 W2 `use_nt`. Rows per local
expert = n_tokens * 16 / 896; the boundary experts*tile-M/top-k = 896*64/16 = 3584 tokens.
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_sorted_tokens__08_8_measuring_at_a_few_tokens_per_call",
        "page": "moe/grouped_sorted_tokens.md", "statements": [292, 296]}

D = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_situv2_has_expert_mask_act_quant8_gate_up_"
     "interleaved_model_dim3584_n_experts112_topk16_inter_dim3072_global_experts896/")
# token count -> the delivered kernel whose workloads include it (or are nearest to it)
PLACES = [
    (8, D + "d536d92628851ec1.json"),       # 0.14 rows per local expert: most experts empty
    (112, D + "a1882dbbadc2d374.json"),     # 2 rows per expert, one 32-row block
    (893, D + "4d6d7e107e66684a.json"),     # 16 rows, one 32-row block per expert (E34)
    (2732, D + "4d6d7e107e66684a.json"),    # 49 rows, one 64-row block per expert (E34)
    (4096, D + "4d6d7e107e66684a.json"),    # 73 rows, 2 64-row blocks per expert: past experts*tile-M/top-k = 3584
    (6144, D + "dd55bf9f56e32769.json"),    # 110 rows, 2 64-row blocks per expert, the >4096 (cached) plan
    (9397, D + "dd55bf9f56e32769.json"),    # 168 rows, 3 64-row blocks per expert (E41)
    (16384, D + "dd55bf9f56e32769.json"),   # 293 rows, 5 64-row blocks per expert (E41)
]
CONTROL_AT = {8, 2732, 16384}
ORIGINAL = {893, 2732, 9397, 16384}


def schema_text(template, tokens):
    raw = json.loads(Path(template).read_text())
    scalars = raw["workloads"][0].get("scalars", {})
    raw["workloads"] = [{"axes": {"n_tokens": t}, "scalars": scalars} for t in tokens]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text()


def arm(mod, s1_bnt=None, s2_nt=None):
    """The delivered run with the plan's stage-1 b_nt and/or stage-2 use_nt replaced."""
    orig = mod._plan

    def plan(tokens, inter):
        unit, stage1, stage2 = orig(tokens, inter)
        stage1, stage2 = dict(stage1), dict(stage2)
        if s1_bnt is not None:
            stage1["b_nt"] = s1_bnt
        if s2_nt is not None:
            stage2["use_nt"] = s2_nt
        return unit, stage1, stage2

    def run(**kw):
        mod._plan = plan
        try:
            return mod.run(**kw)
        finally:
            mod._plan = orig
    return run


def run():
    points, notes = [], []
    mods = {}
    for tokens, impl in PLACES:
        if impl not in mods:
            mods[impl] = kb.load_dir(kb.unpack_impl(impl))
        mod = mods[impl]
        unit, s1, s2 = mod._plan(tokens, 3072)
        assert s2.get("kind") == "layout", s2
        d_bnt, d_nt = s1["b_nt"], bool(s2["use_nt"])
        w1_nt = d_bnt if d_bnt else 2
        rows = tokens * 16 / 896
        tile = s1["tile_m"]
        place = {"op": "fused_moe", "n_tokens": tokens, "model_dim": 3584, "inter_dim": 3072, "n_experts": 112,
                 "global_experts": 896, "topk": 16, "rows_per_local_expert": round(rows, 1),
                 "stage1_tile_m": tile, "stage2_bm": s2["BM"]}
        task = kb.Task(schema_text(impl, [tokens]))
        case = task.cases[0]
        arms = {
            "W1 cached": arm(mod, s1_bnt=0),
            f"W1 nt (b_nt={w1_nt})": arm(mod, s1_bnt=w1_nt),
            "W2 cached": arm(mod, s2_nt=False),
            "W2 nt": arm(mod, s2_nt=True),
        }
        snrs = {}
        for label, fn in arms.items():
            acc = kb.accuracy(task, fn, case)
            snrs[label] = min(v["snr_db"] for v in acc.values())
        notes.append(f"n_tokens={tokens} delivered b_nt={d_bnt} use_nt={d_nt} snr_db={snrs}")
        # the delivered plan is one of the arms in each pair; time all four distinct arms (+ a control copy)
        timed = {"W1 cached": arms["W1 cached"], f"W1 nt (b_nt={w1_nt})": arms[f"W1 nt (b_nt={w1_nt})"]}
        timed["W2 cached" if d_nt else "W2 nt"] = arms["W2 cached" if d_nt else "W2 nt"]
        call = task.kernel_call(case)
        fns = {k: (lambda f=f: f(**call)) for k, f in timed.items()}
        deliv = f"W1 nt (b_nt={w1_nt})" if d_bnt else "W1 cached"
        if tokens in CONTROL_AT:
            fns["delivered (copy)"] = lambda f=arms[deliv]: f(**call)
        t = kb.time_arms(task, fns)
        # stage-1 pair: both with the delivered W2 policy
        claim_nt = tokens <= 3584      # the page: nt B up to one block per expert, cached B at repeated blocks
        points.append(kb.point({**place, "stage": 1, "w2": "nt" if d_nt else "cached"},
                               t["W1 cached"], t[f"W1 nt (b_nt={w1_nt})"],
                               labels=("stage-1 W1 cached (b_nt=0)", f"stage-1 W1 non-temporal (b_nt={w1_nt})"),
                               claim="b" if claim_nt else "a", original=tokens in ORIGINAL and tokens >= 9397,
                               line=296))
        # stage-2 pair: delivered W1 policy, W2 cached vs nt
        other = "W2 cached" if d_nt else "W2 nt"
        a_cached = t[deliv] if not d_nt else t[other]
        b_nt = t[deliv] if d_nt else t[other]
        points.append(kb.point({**place, "stage": 2, "w1_b_nt": d_bnt}, a_cached, b_nt,
                               labels=("stage-2 W2 cached", "stage-2 W2 non-temporal (use_nt)"),
                               claim="b" if claim_nt else "a", original=tokens in ORIGINAL, line=296))
        if tokens in CONTROL_AT:
            points.append(kb.point({**place, "arm": "delivered plan"}, t[deliv], t["delivered (copy)"],
                                   labels=("delivered plan", "delivered plan (copy)"), control=True, line=292))
        points.append(kb.value({**place, "arm": "delivered plan"}, t[deliv], what="delivered plan call time",
                               line=292))
        notes.append(f"n_tokens={tokens} medians " + ", ".join(f"{k} {statistics.median(v):.2f}" for k, v in t.items()))
    return {"points": points, "notes": notes,
            "finding": "stage-1 W1 and stage-2 W2 cache policy of the delivered SiTUv2 plans, flipped one at a time, "
                       "from 8 to 16384 tokens; see points"}
