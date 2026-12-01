"""moe/grouped_group_mapping.md §5 "Tile -> group lookup: four forms and their price", statements at lines 141, 155,
160, 173, 185 (evidence E3, E4, E5, E9, E10, E12, E17):

  141  SGPR table: s_buffer_load, SALU scan and pick ... | O(G) SALU on lgkmcnt | SGPR budget
  155  The owner of tile t is the number of lanes whose inclusive prefix is <= t ... An empty group ties with its
       successor and is skipped; lanes past G hold the total and never count.
  160  (E3, E4, E5) the lane-resident lookup replacing an O(G) chain: +1.72% / 5.3% of cycles / +5.4% ...
  173  (E9, E10) replacing an O(G) scan at entry and another per tile with O(1) lookups ... 1.3-5.4% faster
  185  (E12, E17) monotone carry saves against a per-tile O(G) scan, within 2% of the lane-resident ballot lookup
       at G = 8-256.

The Turbo kernels of the evidence are not on this machine and AKLR has no grouped GEMM op, so the relation is
measured on a minimal Triton grouped GEMM (grouped_lookup.py, beside this file; bf16, M split per group, NT,
128x128x64 tiles, 8 warps) whose arms differ only in the tile -> group lookup. Ruler: AKLR's graph timer with the
cache flushed before each call (kb.time_arms; the task only supplies the clock). Axes: G (8 <= 8 = Turbo's SGPR
limit; 32 = the evidence; 256 = more than one 64-lane chunk), K (512: a short per-tile body where the lookup
weighs most; 2880: the evidence's K), load (balanced; skewed with a quarter of the groups empty), and
non-persistent (one tile a program) against persistent (256 programs walking the tiles).
"""
import os
import sys
sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb

META = {"order": "moe__grouped_group_mapping__05_5_tile_group_lookup_four_forms_and_their",
        "page": "moe/grouped_group_mapping.md", "statements": [141, 155, 160, 173, 185]}

GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
M, N = 16384, 2880
PLACES = [  # (G, K, load); the first is nearest the evidence (gpt-oss G=32, K=2880)
    (32, 2880, "balanced"), (32, 2880, "skewed"), (8, 2880, "balanced"), (256, 2880, "balanced"),
    (256, 2880, "skewed"), (8, 512, "balanced"), (32, 512, "skewed"), (256, 512, "skewed"),
]
ONLY = os.environ.get("KB_PLACES")  # e.g. "0,3" for a quick partial run


def snr_db(out, ref):
    import torch
    err = (out.float() - ref).pow(2).sum()
    return float("inf") if err == 0 else float(10 * torch.log10(ref.pow(2).sum() / err))


def run():
    import torch
    import grouped_lookup as gl
    task = kb.Task(kb.schema_text(GEMM, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    points, accuracy = [], {}
    places = PLACES if not ONLY else [PLACES[int(i)] for i in ONLY.split(",")]
    for G, K, load in places:
        prob = gl.Grouped(gl.lengths(G, M, load), N, K)
        ref = prob.reference().float()
        arms = {}
        names = {("vec", False): "lane-vector count, 1 tile/program", ("scan", False): "per-tile O(G) scalar scan, 1 tile/program",
                 ("table", False): "pre-built tile table (torch cumsum+searchsorted), 1 tile/program",
                 ("vec", True): "lane-vector count, persistent 256", ("scan", True): "per-tile O(G) scalar scan, persistent 256",
                 ("carry", True): "monotone group carry, persistent 256"}
        for key, label in names.items():
            call, out = prob.arm(*key)
            out.zero_()
            call()
            torch.cuda.synchronize()
            s = snr_db(out, ref)
            accuracy[f"G={G},K={K},{load},{label}"] = round(s, 1)
            if s < 80:
                raise RuntimeError(f"{label} wrong at G={G} K={K} {load}: SNR {s:.1f} dB")
            arms[label] = call
        if (G, K, load) == places[0]:  # the control: the same arm under a second label, at the first place only
            arms["lane-vector count, 1 tile/program (again)"] = arms[names[("vec", False)]]
        t = kb.time_arms(task, arms, rounds=16)
        live_tiles = sum(-(-n // prob.BM) for n in gl.lengths(G, M, load)) * prob.nb
        base = {"op": "grouped_gemm", "G": G, "M": M, "N": N, "K": K, "load": load, "live_tiles": live_tiles}
        L = lambda k: names[k]
        np_, p_ = {**base, "grid": "one tile a program"}, {**base, "grid": "persistent 256"}
        orig = (G == 32 and K == 2880)
        if (G, K, load) == places[0]:
            points.append(kb.point(np_, t[L(("vec", False))], t["lane-vector count, 1 tile/program (again)"],
                                   labels=(L(("vec", False)), "lane-vector count, 1 tile/program (again)"),
                                   control=True, line=173))
        points.append(kb.point(np_, t[L(("vec", False))], t[L(("scan", False))], labels=(L(("vec", False)), L(("scan", False))),
                               claim="a" if G >= 32 else None, original=orig, line=173))
        points.append(kb.point(p_, t[L(("vec", True))], t[L(("scan", True))], labels=(L(("vec", True)), L(("scan", True))),
                               claim="a" if G >= 32 else None, original=orig, line=141))
        points.append(kb.point(np_, t[L(("vec", False))], t[L(("table", False))], labels=(L(("vec", False)), L(("table", False))),
                               claim=None, original=orig, line=160))
        points.append(kb.point(p_, t[L(("carry", True))], t[L(("vec", True))], labels=(L(("carry", True)), L(("vec", True))),
                               claim="tie", original=False, line=185))
        points.append(kb.point(p_, t[L(("carry", True))], t[L(("scan", True))], labels=(L(("carry", True)), L(("scan", True))),
                               claim="a", original=False, line=185))
        points.append(kb.point({**base, "grid": "persistent 256 vs one tile a program"}, t[L(("vec", False))], t[L(("vec", True))],
                               labels=(L(("vec", False)), L(("vec", True))), claim=None, original=False, line=185))
        del prob, ref
        torch.cuda.empty_cache()
    return {"points": points, "accuracy_snr_db": accuracy,
            "finding": "tile->group lookup forms on a Triton grouped GEMM; see the verdict lines"}
