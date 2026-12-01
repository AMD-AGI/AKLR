"""moe/grouped_sorted_tokens.md §3 "Grid shape when the tokens fill only a few M-blocks", line 144 (E4):

"At a few tokens per expert the N blocks are the parallelism. ... On an a4w4 atomic stage 2 with tile-M 32, narrowing
tile-N from 256 to 128 to 64 helped at each step (64 against 128: +0.84%, +0.88%, +0.96% in three pairs) ... Race
tile-N downward until the per-block fixed cost wins"

Arms: the delivered a4w4 (MXFP4 x MXFP4) fused MoE b92ebdd4 (model 6144, 65 experts, top-9, inter 2048: stage 2 is
an atomic tile-M 32 GEMM with K = 2048, split over 2 workgroups), its stage-2 tile-N set by the builder's knob
`_S2_TILE_N` to 64 (delivered), 128 or 256. Only stage 2 is timed: the run is called once per variant to fill its
inputs, then the recorded stage-2 launch is replayed. Places: n_tokens 4 .. 512, i.e. 0.55 .. 71 routes per expert.
Tile-N 32 does not build in this builder (ZeroDivisionError), so it is not an arm.
"""
import functools
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_sorted_tokens__03_3_grid_shape_when_the_tokens_fill_only_a",
        "page": "moe/grouped_sorted_tokens.md", "statements": [144]}

IMPL = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
        "fused_moe_shuffled_16x16_model_dim6144_n_experts65_topk9_inter_dim2048/b92ebdd46e149aa2.json")
TOKENS = (4, 16, 64, 128, 256, 512)
TILE_N = (64, 128, 256)
SNR_FLOOR_DB = 25.0  # the delivered kernel's own SNR against aiter's baseline on these inputs is 27.8-43 dB


def variant(tile_n):
    mod = kb.load_dir(kb.unpack_impl(IMPL))  # a module whose knobs can be set (kb.load_impl gives a runnable only)
    mod._S2_TILE_N = tile_n
    mod._N_TOKENS = tuple(range(1, 4097))  # the file lists 4..128; 256 and 512 run the same non-folded path
    real, rec = mod._flydsl_moe_stage2_impl, {}

    def recording(*args, **kwargs):
        rec["stage2"] = functools.partial(real, *args, **kwargs)
        return real(*args, **kwargs)

    mod._flydsl_moe_stage2_impl = recording
    return mod, rec


def run():
    task = kb.Task(kb.schema_text(IMPL, workloads=[{"n_tokens": n} for n in TOKENS]))
    mods = {t: variant(t) for t in TILE_N}
    points, notes = [], []
    for case in task.cases:
        n = int(case.split("=")[1])
        call = task.kernel_call(case)
        arms = {}
        for t, (mod, rec) in mods.items():
            acc = kb.accuracy(task, mod.run, case)["out"]
            notes.append(f"{case} tile-N {t}: SNR {acc['snr_db']:.1f} dB")
            assert acc["snr_db"] > SNR_FLOOR_DB, (case, t, acc)
            mod.run(**call)
            arms[f"tile-N {t}"] = rec["stage2"]
        if n == 16:
            arms["tile-N 64 (again)"] = arms["tile-N 64"]
        times = kb.time_arms(task, arms)
        place = {"op": "fused_moe", "stage": 2, "model_dim": 6144, "n_experts": 65, "topk": 9, "inter_dim": 2048,
                 "n_tokens": n, "routes_per_expert": round(n * 9 / 65, 2), "tile_m": 32, "k_split": 2}
        few = n * 9 / 65 < 32  # every expert's rows fit in one tile-M 32 block on average: the statement's regime
        lab = lambda t: f"stage-2 tile-N {t}, tile-M 32, atomic, K split 2 over workgroups"
        points.append(kb.point(place, times["tile-N 64"], times["tile-N 128"], labels=(lab(64), lab(128)),
                               claim="a" if few else None, original=n in (8, 16, 64, 128), line=144))
        points.append(kb.point(place, times["tile-N 128"], times["tile-N 256"], labels=(lab(128), lab(256)),
                               claim="a" if few else None, original=n in (8, 16, 64, 128), line=144))
        if n == 16:
            points.append(kb.point(place, times["tile-N 64"], times["tile-N 64 (again)"],
                                   labels=(lab(64), lab(64) + " (again)"), control=True, line=144))
    return {"points": points, "notes": notes,
            "finding": "stage-2 tile-N 64 vs 128 vs 256 on a delivered a4w4 tile-M 32 atomic stage 2, 4..512 tokens"}
