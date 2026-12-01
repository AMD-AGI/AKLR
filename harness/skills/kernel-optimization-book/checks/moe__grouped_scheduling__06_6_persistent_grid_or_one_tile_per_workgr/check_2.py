"""moe/grouped_scheduling.md §6 "Persistent grid or one tile per workgroup", the wgrad statements:

line 212 (E24, E25): "fp8 per-tensor wgrad under heavy skew: a grid capped at 2x the CU count left a workgroup that
  drew a hot group's long tile with ~14 more tiles queued behind it. One tile per workgroup was ~26% faster on the
  heaviest config and 8% on the moderate one, unchanged elsewhere ... On its scored shapes a grid of exactly the CU
  count was flat, and every grid between the CU count and the tile count was 1.3-4.9% slower."
line 216 (E26-E28): "Truncating to a persistent grid lost on both MXFP8 kernels: ... variable-K wgrad 11-18% slower
  under skew ..."
line 222 (E29): "bf16 wgrad: a persistent grid-stride loop was 8-18% slower and no flatter under skew."
line 223 (E30): "Persistent across groups (one workgroup walks one tile position through all G groups; grid divided
  by G), MXFP8 variable-K wgrad: its time against the reference kernel went from ~1.02x to 1.23-2.00x."

The Primus-Turbo grouped wgrad kernels are not on this machine. The relation (grid structure of a variable-K grouped
wgrad, under skew) is measured on a minimal bf16 Triton variable-K wgrad kept beside this check (vk_persist.py):
one tile body, 128x128 tiles, group-major tile order; arms differ only in the grid:
  'one tile per workgroup' (grid T), 'persistent grid-stride, grid 256' (= CU count),
  'grid-stride, grid 512 (2x CU cap)', 'persistent across groups (grid = tiles per group)'.
Axes: skew (heavy / moderate / balanced), tiles against 256 CUs (8832 tiles = 34 rounds; 512 = 2 rounds), tokens
per group (K steps per tile: 1024 tokens/group = 16 steps; 128 = 2 steps; 64 = 1 step, where per-tile fixed cost
dominates); where the hot group sits in the group-major stream (first or last).
Ruler: kb.time_arms (graph timer, cache flushed), clock task from the GEMM template.
"""
import os
import sys
sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import torch
import vk_persist as vk

META = {"order": "moe__grouped_scheduling__06_6_persistent_grid_or_one_tile_per_workgr",
        "page": "moe/grouped_scheduling.md", "statements": [212, 216, 222, 223]}
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"


def hist(kind, G, total):
    if kind.endswith(", hot group last"):
        return hist(kind.split(",")[0], G, total)[::-1]
    if kind == "balanced":
        share = [1.0 / G] * G
    else:
        top = {"heavy": [0.62, 0.12, 0.07, 0.05], "moderate": [0.25, 0.10, 0.10, 0.10]}[kind]
        rest = (1.0 - sum(top)) / (G - 4)
        share = top + [rest] * (G - 4)
    return [max(64, int(round(s * total / 64)) * 64) for s in share]


# (name, G, M, N, total tokens, skew)
PLACES = [("gpt-oss-like", 32, 2944, 1536, 32768, "heavy"),
          ("gpt-oss-like", 32, 2944, 1536, 32768, "moderate"),
          ("gpt-oss-like", 32, 2944, 1536, 32768, "balanced"),
          ("gpt-oss-like", 32, 2944, 1536, 32768, "heavy, hot group last"),
          ("gpt-oss-like, short K", 32, 2944, 1536, 4096, "balanced"),
          ("gpt-oss-like, one K step", 32, 2944, 1536, 2048, "balanced"),
          ("2 rounds of tiles", 32, 512, 512, 32768, "heavy"),
          ("2 rounds of tiles", 32, 512, 512, 32768, "balanced")]
ONE = "one tile per workgroup"
ARMS = {"persistent grid-stride, grid 256 (= CUs)": (1, 256),
        "grid-stride, grid 512 (2x CU cap)": (1, 512),
        "persistent across groups (grid = tiles per group)": (2, None)}
LINES = {"persistent grid-stride, grid 256 (= CUs)": (216, 222),
         "grid-stride, grid 512 (2x CU cap)": (212,),
         "persistent across groups (grid = tiles per group)": (223,)}


def run():
    points = []
    clock = kb.Task(kb.schema_text(GEMM, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    errs, regs = [], {}
    for name, G, M, N, total, skew in PLACES:
        tok = hist(skew, G, total)
        x, dy, offs, w = vk.make(tok, M, N)
        ref = vk.reference(x, dy, offs)
        outs = {}
        for label, (mode, grid) in [(ONE, (0, None))] + list(ARMS.items()):
            w.zero_()
            vk.launch(x, dy, offs, w, mode, grid)
            torch.cuda.synchronize()
            err = ((w.float() - ref).abs().max() / ref.abs().max()).item()
            errs.append(err)
            assert err < 1e-2, (name, skew, label, err)
            outs[label] = w.clone()
            regs[label] = vk.regs(mode)
        for label in ARMS:  # same tile body, same K order per tile: the arms must agree bit for bit
            assert torch.equal(outs[label], outs[ONE]), (name, skew, label)
        del outs
        arms = {ONE: lambda: vk.launch(x, dy, offs, w, 0)}
        for label, (mode, grid) in ARMS.items():
            arms[label] = (lambda mode=mode, grid=grid: vk.launch(x, dy, offs, w, mode, grid))
        control = (skew == "heavy" and M == 2944)
        if control:
            arms[ONE + " (2)"] = lambda: vk.launch(x, dy, offs, w, 0)
        t = kb.time_arms(clock, arms)
        tpg = (M // 128) * (N // 128)
        place = {"op": "grouped_gemm_wgrad_variable_k", "groups": G, "m_out": M, "n_out": N, "tiles_per_group": tpg,
                 "tiles": G * tpg, "tokens": total, "skew": skew.split(",")[0], "hot_group": "last" if "last" in skew else "first", "hot_share": round(max(tok) / sum(tok), 3),
                 "dtype": "bf16", "tile": "128x128"}
        for label in ARMS:
            for line in LINES[label]:
                points.append(kb.point(place, t[label], t[ONE], labels=(label, ONE), claim="b", original=False,
                                       line=line))
        if control:
            points.append(kb.point(place, t[ONE + " (2)"], t[ONE], labels=(ONE + " (2)", ONE), control=True,
                                   line=222))
        del x, dy, offs, w, ref
        torch.cuda.empty_cache()
    reg_text = ", ".join(f"{k}: {v[0]} regs / {v[1]} spills" for k, v in regs.items())
    return {"points": points,
            "finding": f"grid structure of a bf16 variable-K wgrad; all arms bit-identical, within {max(errs):.1e} of "
                       f"fp32 torch; {reg_text}"}
