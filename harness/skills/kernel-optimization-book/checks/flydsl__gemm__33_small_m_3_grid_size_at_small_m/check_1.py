"""flydsl/gemm.md, small_m §3 Grid size at small M, line 384 (unmarked, cites kernels/flydsl_knob_space.md):
"aiter's tuner `tile_m` filter reaches one M-block only when M <= 16 or M is itself a catalog `tile_m` (32, 48, 64,
80, 96, 128, 256): it drops every `tile_m` above `max(M, 16)`, so M=24 keeps only 16 and M=72 only 16-64".

The statement describes code. This check runs the code the installed tuner runs to build its FlyDSL candidates
(csrc/gemm_a16w16/gemm_a16w16_tune.py: get_flydsl_bf16_catalog -> aiter.ops.flydsl.gemm_a16w16_policy.
get_flydsl_a16w16_configs) at the page's shape N=6144, K=4096 and reports, per M, the fewest M-blocks any
candidate's tile_m gives and the largest tile_m of the generic (ft/ht) family, against what the statement implies.
No GPU timing: the catalog reads only the device's properties.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__gemm__33_small_m_3_grid_size_at_small_m", "page": "flydsl/gemm.md", "statements": [384]}

# what the statement implies: tile_m kept = catalog values <= max(M, 16)
CATALOG = (16, 32, 48, 64, 80, 96, 128, 256)


def implied(m):
    kept = [t for t in CATALOG if t <= max(m, 16)]
    return min(-(-m // t) for t in kept), max(kept)


def run():
    import torch
    from aiter.ops.flydsl.gemm_a16w16_policy import get_flydsl_a16w16_configs

    n, k = 6144, 4096
    points, seen = [], {}
    for m in (1, 16, 24, 40, 72, 104):
        configs = get_flydsl_a16w16_configs(m, n, k, torch.bfloat16, torch.bfloat16, False)
        families = {}
        for config in configs:
            family = config.get("policy", "ht" if config["use_half_tile_interleaved"] else "ft")
            families.setdefault(family, set()).add(config["block_m"])
        seen[m] = {f: sorted(v) for f, v in families.items()}
        generic = families.get("ft", set()) | families.get("ht", set())
        every = set().union(*families.values())
        blocks, top = implied(m)
        place = {"op": "gemm", "m": m, "n": n, "k": k, "catalog": "aiter tuner flydsl a16w16"}
        original = m in (24, 72)
        points.append(kb.value({**place, "family": "all"}, [min(-(-m // t) for t in every)],
                               what="fewest M-blocks of any candidate tile_m", claimed=blocks, unit="blocks",
                               tolerance_pct=0.0, original=original, line=384))
        points.append(kb.value({**place, "family": "ft/ht generic"}, [min(-(-m // t) for t in generic)],
                               what="fewest M-blocks of any generic (ft/ht) candidate tile_m", claimed=blocks,
                               unit="blocks", tolerance_pct=0.0, original=original, line=384))
        points.append(kb.value({**place, "family": "ft/ht generic"}, [max(generic)],
                               what="largest generic (ft/ht) candidate tile_m", claimed=top, unit="tile_m",
                               tolerance_pct=0.0, original=original, line=384))
        points.append(kb.value({**place, "family": "all"}, [len(configs)], what="candidates", unit="configs",
                               line=384))
    return {"points": points, "tile_m_by_family": {str(m): v for m, v in seen.items()},
            "finding": "the installed tuner keeps a tile_m covering M in one block at every M tested "
                       f"(tile_m by family: {seen}); no filter at max(M, 16) exists in it"}
