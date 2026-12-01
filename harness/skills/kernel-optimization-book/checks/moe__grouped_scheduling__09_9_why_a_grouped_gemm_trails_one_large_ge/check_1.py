"""moe/grouped_scheduling.md §9 "Why a grouped GEMM trails one large GEMM", line 286 (no evidence cited):
"In one launch, CUs run different groups at the same time and their weight slabs compete for L2 (inferred, not
measured with L2 counters); per-group launches keep one slab hot but pay launch and ramp per group."

Turbo's grouped kernels are not on this machine. The relations are measured on a minimal bf16 Triton M-split grouped
GEMM (grouped.py, copied from order 03_3: 128x128x64 tiles, GROUP_M = 2 bands, one tile per workgroup, balanced
tokens) whose arms run the same tile code on the same tiles (outputs bit-identical, checked):
  - one launch, group-major order (identity: consecutive tiles of one group go to all CUs, ~1-2 groups live)
  - one launch, groups interleaved by GROUP_M band (band 0 of every group, then band 1, ...: all G slabs live at once)
    -> the L2-competition half of the statement: more live slabs should cost time.
  - per-group launches (G launches of the same kernel, each over one group's tiles)
    -> the "per-group launches pay launch and ramp" half, against the one-launch group-major order.
  - one dense GEMM of the same tokens against one weight (G = 1): the "one large GEMM" of the heading.
Timed in a CUDA graph with the cache flushed before each call (kbcheck's ruler), so launch cost in a graph is what
is measured; eager launch overhead is not.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_scheduling__09_9_why_a_grouped_gemm_trails_one_large_ge",
        "page": "moe/grouped_scheduling.md", "statements": [286]}
HERE = Path(__file__).resolve().parent
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"

# (groups, tokens per group, N = K): axes are tiles per group against 256 CUs, slab N*K*2 against 4 MiB L2 per XCD,
# all weights G*N*K*2 against the 256 MiB MALL.
PLACES = [(8, 2048, 2048),     # slab 8 MiB > L2, 256 tiles/group = one wave per group, weights 64 MiB
          (8, 8192, 1024),     # slab 2 MiB < L2, 512 tiles/group
          (4, 16384, 4096),    # slab 32 MiB, 4096 tiles/group: launches amortized
          (32, 512, 2048),     # 64 tiles/group < 256 CUs, weights 256 MiB = MALL
          (64, 128, 2048)]     # one M block per group (16 tiles), weights 512 MiB > MALL


def run():
    sys.path.insert(0, str(HERE))
    import torch
    import grouped as gr
    task = kb.Task(kb.schema_text(CLOCK, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    points, notes = [], []
    for G, per, nk in PLACES:
        prob = gr.MSplit([per] * G, nk, nk, seed=G + per)
        dense = gr.MSplit([per * G], nk, nk, seed=1 + per)
        T, tpg = prob.T, prob.T // G
        tpm = prob.tiles_per_mblock
        one = prob.arm(gr.identity(range(T)))
        inter = prob.arm(gr.interleave(G, tpg, 2 * tpm))
        perms = [torch.arange(g * tpg, (g + 1) * tpg, dtype=torch.int32, device="cuda") for g in range(G)]

        def per_group():
            for p in perms:
                gr._msplit[(tpg,)](prob.x, prob.w, prob.y, p, prob.tg, prob.tm0, prob.tm1, prob.tn0, prob.N, prob.K,
                                   BM=gr.BM, BN=gr.BN, BK=gr.BK, num_warps=8, num_stages=2)
            return prob.y
        big = dense.arm(gr.identity(range(dense.T)))
        ref = one().clone()
        snr = gr.snr_db(prob.reference(), ref)
        assert snr > 40, (G, per, nk, snr)
        assert torch.equal(inter(), ref) and torch.equal(per_group(), ref)
        dsnr = gr.snr_db(dense.reference(), big())
        assert dsnr > 40, dsnr
        notes.append(f"G={G} tok={per} nk={nk}: T={T} snr={snr:.1f} dB (dense {dsnr:.1f}), grouped arms bit-identical")
        L1, L2, L3, L4 = ("one launch, group-major order", "one launch, groups interleaved by GROUP_M band",
                          "per-group launches", "one dense GEMM, same tokens, one weight")
        arms = {L1: one, L2: inter, L3: per_group, L4: big}
        control = (G, per, nk) == (8, 2048, 2048)
        if control:
            arms[L1 + " (control copy)"] = prob.arm(gr.identity(range(T)))
        times = kb.time_arms(task, arms)
        place = {"op": "grouped_gemm_msplit_bf16", "groups": G, "tokens_per_group": per, "n": nk, "k": nk,
                 "tiles_per_group": tpg, "slab_mib": nk * nk * 2 // 2 ** 20}
        # L2 competition: all slabs live (interleaved) should be slower than ~one slab live (group-major)
        points.append(kb.point({**place, "q": "live_slabs"}, times[L1], times[L2], labels=(L1, L2), claim="a",
                               line=286))
        # per-group launches pay launch and ramp per group: slower than one launch in group-major order
        points.append(kb.point({**place, "q": "launches"}, times[L1], times[L3], labels=(L1, L3), claim="a",
                               line=286))
        # heading: the grouped GEMM trails one large GEMM of the same tokens
        points.append(kb.point({**place, "q": "vs_dense"}, times[L4], times[L1], labels=(L4, L1), claim="a",
                               line=286))
        points.append(kb.point({**place, "q": "interleave_vs_per_group"}, times[L3], times[L2], labels=(L3, L2),
                               claim=None, line=286))
        if control:
            points.append(kb.point(place, times[L1], times[L1 + " (control copy)"],
                                   labels=(L1, L1 + " (control copy)"), control=True, line=286))
        del prob, dense, arms, one, inter, big
        torch.cuda.empty_cache()
    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    r = run()
    for p in r["points"]:
        print(kb.place_text(p["place"]), p["labels"], round(p["gap_pct"], 2), p["winner"], p.get("claim"))
