"""moe/grouped_scheduling.md §3 "Two schemes both called band-cyclic", XCD band deal on a variable-K wgrad.

line 145 (E13, E14): "The band size matters more than the XCD count. (E13) bf16 wgrad: a band of one N row inside a
group beat the identity order (worst config +1.05%); a band of a whole group's tiles left the worst config 15% below
the narrow band under skew. ... (E14) On bf16 forward/dgrad a band of M blocks raised the 24-config score by 1.4%."

Turbo's bf16 grouped wgrad is not on this machine. Measured on the minimal bf16 Triton variable-K wgrad of
grouped.py (dW[g] = X_g^T dY_g, M = N = 2048, 128x128 tiles, 256 tiles per group listed row-major) whose arms differ
only in the bid -> tile permutation (outputs bit-identical, checked):
    identity             tile = bid (hardware bid % 8)
    band deal, one tile row    runs of N/128 = 16 tiles (one N row of a group) dealt to XCDs x, x+8, ...
    band deal, whole group     runs of 256 tiles (all of one group's tiles on one XCD per run)
Skew 'r:1 hot first': group 0 has r times the tokens of each other group; total 65536 tokens.
The E14 half (forward band of M blocks against the identity order) is read in check_1 (identity against the runs).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_scheduling__03_3_two_schemes_both_called_band_cyclic",
        "page": "moe/grouped_scheduling.md", "statements": [145]}
HERE = Path(__file__).resolve().parent
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
MN = 2048
ID, ROW, GRP = ("identity XCD order", "band deal, run of one tile row (16 tiles)",
                "band deal, run of a whole group (256 tiles)")
PLACES = [(32, 1), (32, 8), (32, 32), (8, 1), (8, 8)]


def run():
    sys.path.insert(0, str(HERE))
    import torch
    import grouped as gr
    from check_2 import tokens_of
    task = kb.Task(kb.schema_text(CLOCK, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    points, notes = [], []
    for G, r in PLACES:
        prob = gr.WGrad(tokens_of(G, r, "first"), MN, MN, seed=G * 100 + r)
        order = list(range(prob.T))
        arms = {ID: order, ROW: gr.deal(order, prob.tn), GRP: gr.deal(order, prob.tpg)}
        if (G, r) == (32, 1):
            arms[ROW + " (control copy)"] = gr.deal(order, prob.tn)
        calls = {k: prob.arm(p) for k, p in arms.items()}
        ref = calls[ID]().clone()
        snr = gr.snr_db(prob.reference(), ref)
        assert snr > 40, (G, r, snr)
        for k, c in calls.items():
            assert torch.equal(c(), ref), k
        notes.append(f"G={G} {r}:1: T={prob.T} snr={snr:.1f} dB, arms bit-identical")
        t = kb.time_arms(task, calls)
        place = {"op": "grouped_gemm_wgrad_bf16", "groups": G, "m": MN, "n": MN, "tokens": 65536,
                 "skew": f"{r}:1", "hot": "first" if r > 1 else "none"}
        points.append(kb.point(place, t[ROW], t[ID], labels=(ROW, ID), claim="a" if r > 1 else None,
                               original=G == 32, line=145))
        points.append(kb.point(place, t[ROW], t[GRP], labels=(ROW, GRP), claim="a" if r > 1 else None,
                               original=G == 32, line=145))
        if (G, r) == (32, 1):
            points.append(kb.point(place, t[ROW], t[ROW + " (control copy)"],
                                   labels=(ROW, ROW + " (control copy)"), control=True, line=145))
        del prob, calls
        torch.cuda.empty_cache()
    return {"points": points, "finding": "; ".join(notes)}
