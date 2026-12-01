"""moe/grouped_tile_pricing.md §3 "Few tokens per group: when BLOCK_M = 128 pays"
  line 102 (unmarked): halving BLOCK_M (256 -> 128) pays only while the whole 128-row grid fits in one round,
      G * ceil(pm / 128) * ceil(N / 256) <= N_CU.
  line 108 (E12, E13): past the gate BLOCK_M = 128 loses; at ~3x that M the 256-row tile is 58% faster; at
      production sizes (4096 tokens per expert) BLOCK_M = 128 is 21-23% slower.
  line 111 (E15): a grid bound hard-coded for 256 rows launched with BLOCK_M = 128 covers half the tiles and reads
      "faster"; with the bound recomputed it is slower.

Turbo's fp8 grouped dgrad / MXFP8 kernels are not on this machine. The relation is general (tile count against
256 CUs), so it is measured on a minimal bf16 Triton M-split grouped GEMM (grouped_bm.py) whose one knob is
BLOCK_M: 128x256x64 (122 VGPRs, 0 spills) against 256x256x32 (256 VGPRs, 2 spills), 8 warps, one tile per
workgroup, group-major order, balanced groups. Both arms read the same inputs; outputs are checked against an fp32
reference (gate 40 dB; the half-grid arm is shown to fail it).
Axes: tiles of the 128-row grid against 256 CUs (the gate), groups G, N, K = 2048 fixed.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_tile_pricing__03_3_few_tokens_per_group_when_block_m_128_",
        "page": "moe/grouped_tile_pricing.md", "statements": [102, 108, 111]}
HERE = Path(__file__).resolve().parent
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
K = 2048
N_CU = 256
# (G, tokens per group, N)
PLACES = [(1, 512, 8192),    # 128 tiles at BM 128: inside the gate
          (1, 1024, 8192),   # 256: on the gate
          (1, 1280, 8192),   # 320: E12's first losing place
          (1, 4096, 8192),   # 1024: E12's +58% place
          (8, 256, 2048),    # 128: inside, grouped
          (8, 512, 2048),    # 256: on the gate, grouped
          (8, 1024, 2048),   # 512: outside, grouped
          (8, 4096, 2048)]   # 2048: E13's 4096 tokens per expert
L128, L256 = "BLOCK_M 128 (128x256x64 tile)", "BLOCK_M 256 (256x256x32 tile)"
LHALF = "BLOCK_M 128, grid sized for 256-row tiles (half the tiles launched)"


def run():
    sys.path.insert(0, str(HERE))
    import torch
    import grouped_bm as gr
    task = kb.Task(kb.schema_text(CLOCK, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    points, notes = [], []
    for G, pm, N in PLACES:
        prob = gr.Problem(G, pm, N, K, seed=G * 7 + pm)
        a128, a256 = prob.arm(128), prob.arm(256)
        ref = prob.reference()
        s128, s256 = gr.snr_db(ref, a128()), gr.snr_db(ref, a256())
        assert s128 > 40 and s256 > 40, (G, pm, N, s128, s256)
        tiles = prob.tiles(128)
        arms = {L128: a128, L256: a256}
        control = (G, pm, N) == (1, 1280, 8192)
        half = (G, pm, N) == (8, 4096, 2048)
        if control:
            arms[L128 + " (control copy)"] = prob.arm(128)
        if half:
            ahalf = prob.arm(128, grid_bm=256)
            shalf = gr.snr_db(ref, ahalf())
            arms[LHALF] = ahalf
            notes.append(f"half grid: {ahalf.grid} of {a128.grid} tiles launched, SNR {shalf:.1f} dB (fails)")
        notes.append(f"G={G} pm={pm} N={N}: tiles128={tiles} snr {s128:.1f}/{s256:.1f} dB")
        times = kb.time_arms(task, arms)
        place = {"op": "grouped_gemm_msplit_bf16", "groups": G, "tokens_per_group": pm, "n": N, "k": K,
                 "tiles_bm128": tiles, "tiles_bm128_over_cus": round(tiles / N_CU, 3)}
        inside = tiles <= N_CU
        # 102: inside the gate BM 128 pays (a); 108: outside it BM 256 wins (b)
        points.append(kb.point(place, times[L128], times[L256], labels=(L128, L256),
                               claim="a" if inside else "b", line=102 if inside else 108,
                               original=(G, pm) in ((1, 1280), (1, 4096), (8, 4096))))
        if control:
            points.append(kb.point(place, times[L128], times[L128 + " (control copy)"],
                                   labels=(L128, L128 + " (control copy)"), control=True, line=108))
        if half:
            # 111: the half grid reads faster than the full BM 128 grid (the artefact) ...
            points.append(kb.point({**place, "q": "half_grid_artefact"}, times[LHALF], times[L128],
                                   labels=(LHALF, L128), claim="a", line=111))
            # ... and it also reads faster than BM 256, which the full grid does not
            points.append(kb.point({**place, "q": "half_grid_vs_bm256"}, times[LHALF], times[L256],
                                   labels=(LHALF, L256), claim="a", line=111))
        del prob, arms, a128, a256
        torch.cuda.empty_cache()
    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    r = run()
    print(r["finding"])
    for p in r["points"]:
        print(kb.place_text(p["place"]), p["labels"], round(p["gap_pct"], 2), p["winner"], p.get("claim"))
