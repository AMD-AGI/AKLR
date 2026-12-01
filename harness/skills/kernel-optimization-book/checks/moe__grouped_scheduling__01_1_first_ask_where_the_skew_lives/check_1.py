"""moe/grouped_scheduling.md §1 "First ask where the skew lives".

line 70 (E1): "Copying the forward settings (GROUP_M = 2, eight contiguous XCD slices) to the variable-K wgrad of the
  same MXFP4 kernel ran wgrad at 0.38-0.55x speed: under skew the slices gave one XCD the four largest groups, 86%
  of the work."
line 73 (unmarked): "On wgrad, any partition coarser than one tile leaves up to one run of the heaviest group as
  imbalance ... runs of 8 tiles ... 14% of the launch. Only the hardware's own bid % 8 (run length 1) is exact."
line 76 (unmarked): "Do not share one default configuration ... between the M-split path and the variable-K path."

The Primus-Turbo MXFP4 grouped GEMM is not on this machine. The relation (where the tiles of a variable-K launch go
across XCDs, under skew) is measured on a minimal bf16 Triton variable-K wgrad kept beside this check
(vk_wgrad.py): same code for every arm, only the tile -> bid permutation differs:
  'bid%8 round-robin' (identity), 'runs of 8 tiles per XCD', '8 contiguous XCD slices'.
Ruler: kb.time_arms (graph timer, cache flushed), clock task from the GEMM template.
"""
import os
import sys
sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import torch
import vk_wgrad as vk

META = {"order": "moe__grouped_scheduling__01_1_first_ask_where_the_skew_lives",
        "page": "moe/grouped_scheduling.md", "statements": [70, 73]}
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"


def hist(kind, G, total, hot_at=(0, 1, 2, 3)):
    if kind == "balanced":
        share = [1.0 / G] * G
    else:
        top = {"heavy": [0.62, 0.12, 0.07, 0.05], "moderate": [0.25, 0.10, 0.10, 0.10],
               "mild": [0.045, 0.035, 0.035, 0.035]}[kind]
        rest = (1.0 - sum(top)) / (G - 4)
        share = [rest] * G
        for i, s in zip(hot_at, top):
            share[i] = s
    tok = [int(round(s * total / 64)) * 64 for s in share]
    return tok


# (name, G, M, N, total tokens, skew, positions of the 4 largest groups, longer runs to time as well)
PLACES = [
    ("gpt-oss-like", 32, 2944, 1536, 32768, "heavy", (0, 1, 2, 3), (46, 138)),  # 276 tiles/group, the page's example
    ("gpt-oss-like", 32, 2944, 1536, 32768, "mild", (0, 1, 2, 3), ()),
    ("16 tiles/group", 32, 512, 512, 32768, "heavy", (0, 1, 2, 3), ()),     # a run of 8 is half a group
    ("gpt-oss-like", 32, 2944, 1536, 32768, "moderate", (0, 1, 2, 3), ()),
    ("gpt-oss-like", 32, 2944, 1536, 32768, "balanced", (0, 1, 2, 3), ()),
    ("gpt-oss-like", 32, 2944, 1536, 32768, "heavy", (0, 8, 16, 24), ()),  # hot groups in different slices
    ("few tiles", 8, 512, 512, 32768, "heavy", (0, 1, 2, 3), ()),           # 16 tiles/group, 128 tiles < 256 CUs
]


def run():
    points = []
    clock = kb.Task(kb.schema_text(GEMM, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    errs = []
    for name, G, M, N, total, skew, hot, longer in PLACES:
        tok = hist(skew, G, total, hot)
        x, dy, offs, w = vk.make(tok, M, N)
        ref = vk.reference(x, dy, offs)
        for r in (1, 8, 0) + tuple(longer):
            w.zero_()
            vk.launch(x, dy, offs, w, r)
            torch.cuda.synchronize()
            err = ((w.float() - ref).abs().max() / ref.abs().max()).item()
            errs.append(err)
            assert err < 1e-2, (name, skew, r, err)
        arms = {"bid%8 round-robin": lambda: vk.launch(x, dy, offs, w, 1),
                "runs of 8 tiles per XCD": lambda: vk.launch(x, dy, offs, w, 8),
                "8 contiguous XCD slices": lambda: vk.launch(x, dy, offs, w, 0)}
        for r in longer:
            arms[f"runs of {r} tiles per XCD"] = (lambda r=r: vk.launch(x, dy, offs, w, r))
        control = (skew == "heavy" and hot == (0, 1, 2, 3) and G == 32)
        if control:
            arms["bid%8 round-robin (2)"] = lambda: vk.launch(x, dy, offs, w, 1)
        t = kb.time_arms(clock, arms)
        tpg = (M // 128) * (N // 128)
        place = {"op": "grouped_gemm_wgrad_variable_k", "groups": G, "m_out": M, "n_out": N, "tiles_per_group": tpg,
                 "tiles": G * tpg, "tokens": total, "skew": skew, "hot_groups_at": "-".join(map(str, hot)),
                 "hot_share": round(max(tok) / sum(tok), 3), "dtype": "bf16", "tile": "128x128"}
        points.append(kb.point(place, t["8 contiguous XCD slices"], t["bid%8 round-robin"],
                               labels=("8 contiguous XCD slices", "bid%8 round-robin"), claim="b",
                               original=False, line=70))
        points.append(kb.point(place, t["runs of 8 tiles per XCD"], t["bid%8 round-robin"],
                               labels=("runs of 8 tiles per XCD", "bid%8 round-robin"), claim="b",
                               original=False, line=73))
        for r in longer:
            points.append(kb.point(place, t[f"runs of {r} tiles per XCD"], t["bid%8 round-robin"],
                                   labels=(f"runs of {r} tiles per XCD", "bid%8 round-robin"), claim="b",
                                   original=False, line=73))
        if control:
            points.append(kb.point(place, t["bid%8 round-robin (2)"], t["bid%8 round-robin"],
                                   labels=("bid%8 round-robin (2)", "bid%8 round-robin"), control=True, line=70))
        del x, dy, offs, w, ref
        torch.cuda.empty_cache()
    return {"points": points,
            "finding": f"tile->XCD placement on a variable-K wgrad; outputs within {max(errs):.1e} of fp32 torch"}
