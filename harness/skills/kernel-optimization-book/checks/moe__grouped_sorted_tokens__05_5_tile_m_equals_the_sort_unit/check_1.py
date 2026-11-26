"""moe/grouped_sorted_tokens.md, section 5 "Tile-M equals the sort unit", on the inter-3072 MXFP8 x MXFP4 SiTUv2 MoE.

line 218 (E13): "A tile-M smaller than the block splits it into several M-tiles, and every M-tile streams the
  expert's weight slab again ... tile-M 32 cut its time by 16-34% at the larger batches."
line 223 (E14): "Non-temporal B lost on tile-M 16 (three of four batch sizes much slower) and paid on tile-M 32;
  a 256-deep K tile lost on its own and paid on tile-M 32 with non-temporal B. Sweep them as one axis."
line 226 (no evidence): "A tile-M larger than the sort unit is not available when the unit must be a multiple of
  tile-M; to try one, change the sort unit with it."

E13/E14 were measured on a 4-rank comm-fused a8w4 stage-2 megakernel (GLM-5.2 TP4/EP4) that is not on this machine.
The relation is measured here on the delivered FlyDSL two-stage MoE d536d92628851ec1 (model dim 3584, inter 3072,
112 local of 896 experts, top-16, expert mask; its stage 2 is the MXFP8 x MXFP4 down GEMM, w2 616 MB). In this
stage-2 GEMM a 16-row tile only exists strided over a 32-row scale chunk, so "tile-M smaller than the sort unit" is
measured one size up: tile-M 32 inside a 64-row sort unit (two M-tiles per sort block) against tile-M 64. Stage 1
(tile-M 64) and the sort are the same in every arm; the readings are the whole MoE call, so the gap is stage 2's.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
from common import kb  # noqa: E402

META = {"order": "moe__grouped_sorted_tokens__05_5_tile_m_equals_the_sort_unit",
        "page": "moe/grouped_sorted_tokens.md", "statements": [218, 223, 226]}
TOKENS = [128, 512, 2048, 8192]
INTER = 3072
S1_64 = dict(tile_m=64, tile_n=128, tile_k=256, waves_per_eu=4, b_nt=0, xcd_swizzle=0)
MIN_SNR = 35.0  # dB against aiter's baseline: the delivered kernel reads 50-60, atomic-order variants 42-58; a wrong tile reads < 10


def s2(bm, bk=128, nt=False, sbm=None):
    return dict(kind="layout", BM=bm, BN=256, BK=bk, epilog="atomic", use_nt=nt, SBM=sbm or bm, spart=None,
                fp8_route=False, real_rows=False)


def run():
    mod = c.load(c.D536)
    task = c.task(c.D536, TOKENS)
    points, snrs = [], {}
    for case, tokens in zip(task.cases, TOKENS):
        arm = lambda block_m, stage1, **k: c.plan_arm(mod, tokens, INTER, block_m, stage1, **s2(**k))  # noqa: E731
        arms = {
            "unit 64, tile-M 32 (2 M-tiles/block), cached B, BK 128": arm(64, S1_64, bm=32, sbm=64),
            "unit 64, tile-M 32 (2 M-tiles/block), nt B, BK 128": arm(64, S1_64, bm=32, sbm=64, nt=True),
            "unit 64, tile-M 32 (2 M-tiles/block), cached B, BK 256": arm(64, S1_64, bm=32, sbm=64, bk=256),
            "unit 64, tile-M 64, cached B, BK 128": arm(64, S1_64, bm=64),
            "unit 64, tile-M 64, nt B, BK 128": arm(64, S1_64, bm=64, nt=True),
            "unit 64, tile-M 64, cached B, BK 256": arm(64, S1_64, bm=64, bk=256),
            "unit 64, tile-M 64, nt B, BK 256": arm(64, S1_64, bm=64, nt=True, bk=256),
            "unit 32, tile-M 32, cached B, BK 128": arm(32, dict(S1_64, tile_m=32), bm=32),
        }
        for label, fn in arms.items():
            snr = kb.accuracy(task, fn, case)["out"]["snr_db"]
            snrs[f"{tokens}: {label}"] = round(snr, 1)
            if not snr >= MIN_SNR:
                raise AssertionError(f"{label} at {case}: SNR {snr:.1f} dB < {MIN_SNR}")
        if tokens == 2048:
            arms["unit 64, tile-M 64, cached B, BK 128 (second label)"] = arms["unit 64, tile-M 64, cached B, BK 128"]
        t = kb.time_kernels(task, case, arms)
        place = {"op": "fused_moe", "n_tokens": tokens, "model_dim": 3584, "inter_dim": INTER, "n_experts": 112,
                 "global_experts": 896, "topk": 16, "routes_per_local_expert": round(tokens * 16 / 896, 1),
                 "dtype": "mxfp8 x mxfp4", "stage2_epilog": "atomic"}

        def cmp(a, b, line, claim, **extra):
            points.append(kb.point(dict(place, **extra), t[a], t[b], labels=(a, b), claim=claim, line=line))

        # 218: tile-M equal to the sort unit beats tile-M half of it (every M-tile streams the slab again)
        cmp("unit 64, tile-M 64, cached B, BK 128", "unit 64, tile-M 32 (2 M-tiles/block), cached B, BK 128", 218,
            "a", b_policy="cached", tile_k=128)
        cmp("unit 64, tile-M 64, nt B, BK 128", "unit 64, tile-M 32 (2 M-tiles/block), nt B, BK 128", 218, "a",
            b_policy="nt", tile_k=128)
        # 223: nt B loses on the split tile, pays on the tile equal to the unit
        cmp("unit 64, tile-M 32 (2 M-tiles/block), cached B, BK 128",
            "unit 64, tile-M 32 (2 M-tiles/block), nt B, BK 128", 223, "a", tile_m=32, sort_unit=64)
        cmp("unit 64, tile-M 64, nt B, BK 128", "unit 64, tile-M 64, cached B, BK 128", 223, "a", tile_m=64,
            sort_unit=64)
        # 223: BK 256 loses on its own, pays with tile-M = unit and nt B
        cmp("unit 64, tile-M 32 (2 M-tiles/block), cached B, BK 128",
            "unit 64, tile-M 32 (2 M-tiles/block), cached B, BK 256", 223, "a", tile_m=32, sort_unit=64,
            b_policy="cached")
        cmp("unit 64, tile-M 64, cached B, BK 128", "unit 64, tile-M 64, cached B, BK 256", 223, "a", tile_m=64,
            sort_unit=64, b_policy="cached")
        cmp("unit 64, tile-M 64, nt B, BK 256", "unit 64, tile-M 64, nt B, BK 128", 223, "a", tile_m=64,
            sort_unit=64, b_policy="nt")
        # 226: a larger tile-M needs a larger sort unit; unit 32/tile 32 against unit 64/tile 64 (no claim)
        cmp("unit 64, tile-M 64, cached B, BK 128", "unit 32, tile-M 32, cached B, BK 128", 226, None)
        if tokens == 2048:
            points.append(kb.point(dict(place, arm="unit 64, tile-M 64, cached B, BK 128"),
                                   t["unit 64, tile-M 64, cached B, BK 128"],
                                   t["unit 64, tile-M 64, cached B, BK 128 (second label)"],
                                   labels=("tile-M 64", "tile-M 64 (second label)"), control=True, line=218))
    return {"points": points, "snr_db": snrs,
            "finding": "whole-MoE readings of stage-2 tile-M / sort unit / B policy / BK variants of d536"}
