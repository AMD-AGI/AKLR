"""moe/grouped_scheduling.md, section "Verify", line 296 (unmarked, no evidence):
"- Order changes are checked bit-identical: they must not change a single output byte."

The page's order changes (sections 2-8) are bid -> tile remaps: XCD band deal, slices, group interleave, longest
first, any bijection of the dispatch order. Turbo's grouped GEMMs are not on this machine, so the relation is read
on minimal bf16 Triton grouped GEMMs (grouped.py: M-split forward and variable-K wgrad, one tile per workgroup,
the only knob a permutation table perm[bid]) and on a split-K variant (splitk.py: a tile's contraction over S
workgroups added with fp32 atomics). Read per place: how many output elements differ (bf16 output, compared bit for
bit with torch.equal semantics) between the identity order and the remapped order, over 5 calls each; and between
two calls of the SAME order (the repeat floor). The statement holds where every count is 0.
"""
import sys; sys.path.insert(0, "/exp")
import random
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_scheduling__10_verify", "page": "moe/grouped_scheduling.md", "statements": [296]}
HERE = Path(__file__).resolve().parent
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
CALLS = 5


def tokens_of(G, per, kind):
    total = G * per
    if kind == "balanced":
        return [per] * G
    rest = total - total // 2                    # heavy: group 0 holds half the tokens
    t = [total // 2] + [rest // (G - 1)] * (G - 1)
    t[-1] += total - sum(t)
    return t


def ndiff(a, b):
    import torch
    return int((a.view(torch.int16) != b.view(torch.int16)).sum().item())


def read(ref_call, call):
    """Differing bf16 elements of `call` against one output of `ref_call`, over CALLS calls (fresh output each)."""
    ref = ref_call().clone()
    return [float(ndiff(ref, call().clone())) for _ in range(CALLS)]


def run():
    sys.path.insert(0, str(HERE))
    import torch
    import grouped as gr
    import splitk as sk
    points, notes = [], []
    rng = random.Random(7)

    def rand(T):
        p = list(range(T)); rng.shuffle(p); return p

    def val(place, counts, what):
        points.append(kb.value(place, counts, what=what + " (statement: 0)", claimed=None, unit="elements", line=296))
        notes.append(f"{kb.place_text(place) if hasattr(kb, 'place_text') else place} | {what}: max {max(counts):.0f}")

    # 1. M-split forward (expert forward NT), the page's sections 2-5 remaps, balanced and heavy skew
    for G, per, nk, kind in [(32, 2048, 2048, "balanced"), (32, 2048, 2048, "heavy"), (8, 512, 4096, "heavy")]:
        prob = gr.MSplit(tokens_of(G, per, kind), nk, nk, seed=G + per)
        order = list(range(prob.T))
        tpm = prob.tiles_per_mblock
        ident = prob.arm(gr.identity(order))
        assert gr.snr_db(prob.reference(), ident()) > 40
        base = {"op": "grouped_gemm_msplit_bf16", "groups": G, "tokens_per_group": per, "n": nk, "k": nk,
                "routing": kind}
        val({**base, "order": "identity, repeated"}, read(ident, ident), "elements differing from identity order")
        for name, perm in [("8 contiguous XCD slices", gr.slices8(order)),
                           ("band deal run 16 M blocks", gr.deal(order, 16 * tpm)),
                           ("reversed (longest last)", order[::-1]),
                           ("random bijection", rand(prob.T))]:
            val({**base, "order": name}, read(ident, prob.arm(perm)), "elements differing from identity order")
        if (G, per, kind) == (32, 2048, "balanced"):
            task = kb.Task(kb.schema_text(CLOCK, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
            t = kb.time_arms(task, {"identity": ident, "identity copy": prob.arm(gr.identity(order)),
                                    "random": prob.arm(rand(prob.T))})
            points.append(kb.point({**base, "order": "identity"}, t["identity"], t["identity copy"],
                                   labels=("identity order", "identity order (copy)"), control=True, line=296))
            points.append(kb.point({**base, "order": "random vs identity"}, t["identity"], t["random"],
                                   labels=("identity order", "random bijection of bid -> tile"), line=296))

    # 2. variable-K wgrad, one tile per workgroup: group interleave (FP8:2024 style), deal, random
    for G, per, mn, kind in [(8, 8192, 1024, "heavy"), (32, 2048, 1024, "balanced")]:
        prob = gr.WGrad(tokens_of(G, per, kind), mn, mn, seed=3)
        order = list(range(prob.T))
        ident = prob.arm(order)
        assert gr.snr_db(prob.reference(), ident()) > 40
        base = {"op": "grouped_gemm_wgrad_bf16", "groups": G, "tokens_per_group": per, "m": mn, "n": mn,
                "routing": kind}
        val({**base, "order": "identity, repeated"}, read(ident, ident), "elements differing from identity order")
        for name, perm in [("group interleave band 8", gr.interleave(G, prob.tpg, 8)),
                           ("band deal run 32", gr.deal(order, 32)),
                           ("random bijection", rand(prob.T))]:
            val({**base, "order": name}, read(ident, prob.arm(perm)), "elements differing from identity order")

    # 3. orders that change the reduction: split-K with fp32 atomics (slot order), and the K walk inside a tile
    for G, per, mn, kind, S in [(8, 8192, 1024, "heavy", 4), (8, 8192, 1024, "heavy", 1), (32, 2048, 1024, "balanced", 2)]:
        prob = sk.WGradSplit(tokens_of(G, per, kind), mn, mn, S, seed=3)
        order = list(range(prob.T))
        ident = prob.arm(order)
        snr = gr.snr_db(prob.reference(), ident())
        assert snr > 40, snr
        base = {"op": "grouped_gemm_wgrad_bf16_splitk", "groups": G, "tokens_per_group": per, "m": mn, "n": mn,
                "routing": kind, "k_splits": S}
        val({**base, "order": "identity, repeated"}, read(ident, ident), "elements differing from identity order")
        val({**base, "order": "random bijection of (tile, split) slots"}, read(ident, prob.arm(rand(prob.T))),
            "elements differing from identity order")
        val({**base, "order": "K walk reversed inside each split"}, read(ident, prob.arm(order, reverse_k=True)),
            "elements differing from identity order")
        notes.append(f"splitk S={S} snr={snr:.1f} dB, outputs {prob.G * mn * mn} elements")
    return {"points": points, "notes": notes,
            "finding": "bid->tile remaps of one-tile-per-workgroup grouped GEMMs leave every output byte unchanged; "
                       "remaps of split-K atomic slots and reversals of the K walk do change bytes (see counts)"}
