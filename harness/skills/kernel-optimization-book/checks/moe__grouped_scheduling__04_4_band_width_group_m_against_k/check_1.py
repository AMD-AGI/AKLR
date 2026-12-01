"""moe/grouped_scheduling.md §4 "Band width (GROUP_M) against K", on a grouped M-split GEMM.

line 170: "Two terms pull against each other: B traffic falls as 1/GROUP_M (each band re-streams B), and the band's
A footprint GROUP_M x BLOCK_M x K x bytes must fit an XCD's 4 MiB L2. Only K moves the second term."
line 172 (E19): "MXFP8 NT: at K = 2944 (A band 2.88 MiB at GROUP_M = 4) the peak was GROUP_M = 4; at K = 5760
(5.62 MiB) it was 8 -- GROUP_M 2/4/8/16 scored 1.010/1.036/1.045/1.031. 'A band <= 4 MiB' alone would pick 2, the
worst point. One global GROUP_M = 8 cost 0.21% on the geomean: 1.1% faster on one config and 3.0% slower on another K."
line 176 (first half): "Key the choice on K: switch to the wider band when GROUP_M x BLOCK_M x K crosses 4 MiB"
line 181 (E21): "It does not carry across layouts. The same K rule on fp8 NN dgrad cost 1.2 points"
line 187 (E22): "bf16 forward/dgrad: GROUP_M 1/2/4/8 within 1% once the XCD band deal was in."

Turbo's MXFP8 / fp8 / bf16 grouped kernels are not on this machine. The relation (GROUP_M against K) is measured on
a minimal bf16 Triton grouped M-split GEMM (bandgemm.py, 128x128x64 tiles, one tile per workgroup) whose arms differ
only in the tile order: GROUP_M M blocks per band, tiles column-major in a band, then an XCD placement of that order.
bf16 at BLOCK_M 128 has the same A-band bytes as fp8 at BLOCK_M 256 (E19's 2.88 / 5.62 MiB at GROUP_M 4 for K 2944 /
5760). 16 groups x 2048 tokens (16 M blocks per group), balanced; N / K from gpt-oss (fwd gate_up K 2944 N 5760, dgrad
gate_up K 5760 N 2944). Every point compares GROUP_M x against GROUP_M 8 (the global value of E19) at one place.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_scheduling__04_4_band_width_group_m_against_k",
        "page": "moe/grouped_scheduling.md", "statements": [170, 172, 176, 181, 187]}
HERE = Path(__file__).resolve().parent
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
GMS = (1, 2, 4, 8, 16)
MIB = 1 << 20

# (K, N, layout, placement)
PLACES = [(2944, 5760, "nt", "slices"),     # E19 K = 2944 (fwd gate_up shape)
          (5760, 2944, "nt", "slices"),     # E19 K = 5760 (dgrad gate_up shape)
          (1024, 2944, "nt", "slices"),     # A band 4 MiB only at GROUP_M 16
          (11520, 2944, "nt", "slices"),    # A band > 4 MiB already at GROUP_M 2
          (2944, 2944, "nt", "slices"),     # N axis at E19's K
          (1024, 5760, "nt", "slices"),     # N axis at small K
          (11520, 5760, "nt", "slices"),    # N axis at large K
          (5760, 2944, "nt", "identity"),   # no XCD remap: a band spread over all XCDs
          (2944, 5760, "nt", "deal"),       # E22: band deal, runs of one group's M blocks
          (5760, 2944, "nt", "deal"),
          (2944, 5760, "nn", "slices"),     # E21: NN layout, B[K, N]
          (5760, 2944, "nn", "slices")]


def claim_of(K, layout, placement, gm):
    """What the page says GROUP_M gm does against GROUP_M 8 (a = gm, b = 8), or None where it says nothing."""
    if placement == "deal":                       # line 187: 1/2/4/8 within 1%
        return "tie" if gm in (1, 2, 4) else None, 187
    if layout == "nn":                            # line 181: the K rule's narrower band (4 at K < 4096) loses on NN
        return ("b" if (K == 2944 and gm == 4) else None), 181
    if placement != "slices":
        return None, 170
    if K == 2944:                                 # line 172: peak at 4, 2 the worst point
        return {4: "a", 2: "b", 16: "b"}.get(gm), 172
    if K == 5760:                                 # line 172: peak at 8; 2/4/16 below it
        return ("b" if gm in (2, 4, 16) else None), 172
    return None, 176                              # other K: the footprint rule of lines 170/176 (read off the table)


def run():
    sys.path.insert(0, str(HERE))
    import torch
    import bandgemm as bg
    task = kb.Task(kb.schema_text(CLOCK, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    points, notes = [], []
    for K, N, layout, placement in PLACES:
        prob = bg.Problem([2048] * 16, N, K, layout=layout, seed=K + N)
        run_tiles = 16 * (N // 128)               # one group's M blocks (16) x the N tiles
        arms = {gm: prob.arm(gm, placement, run_tiles) for gm in GMS}
        label = lambda gm: f"GROUP_M {gm} (A band {gm * 128 * K * 2 / MIB:.2f} MiB), {placement} XCD placement"
        calls = {label(gm): c for gm, c in arms.items()}
        control = (K, N, layout, placement) == (5760, 2944, "nt", "slices")
        if control:
            calls["control copy of GROUP_M 8"] = prob.arm(8, placement, run_tiles)
        ref = arms[1]().clone()
        snr = bg.snr_db(prob, ref)
        assert snr > 40, (K, N, layout, placement, snr)
        for k, c in calls.items():
            assert torch.equal(c(), ref), k
        notes.append(f"K={K} N={N} {layout} {placement}: T={prob.T} snr={snr:.1f} dB, arms bit-identical")
        times = kb.time_arms(task, calls)
        place = {"op": "grouped_gemm_msplit_bf16", "groups": 16, "tokens_per_group": 2048, "n": N, "k": K,
                 "layout": layout, "xcd_placement": placement, "tile": "128x128x64"}
        orig = layout == "nt" and placement == "slices" and (K, N) in ((2944, 5760), (5760, 2944))
        for gm in GMS:
            if gm == 8:
                continue
            claim, line = claim_of(K, layout, placement, gm)
            points.append(kb.point({**place, "group_m": f"{gm} vs 8"}, times[label(gm)], times[label(8)],
                                   labels=(label(gm), label(8)), claim=claim,
                                   original=orig and claim is not None, line=line))
        if control:
            points.append(kb.point({**place, "group_m": "8 vs 8"}, times[label(8)],
                                   times["control copy of GROUP_M 8"], labels=(label(8), "control copy of GROUP_M 8"),
                                   control=True, line=172))
        med = {gm: sorted(times[label(gm)])[len(times[label(gm)]) // 2] for gm in GMS}
        notes.append(f"K={K} N={N} {layout} {placement} medians us: " +
                     " ".join(f"gm{gm}={med[gm]:.0f}" for gm in GMS))
    return {"points": points, "notes": notes,
            "finding": "GROUP_M 1-16 against GROUP_M 8 per K / N / layout / XCD placement; see notes for medians"}


if __name__ == "__main__":
    out = run()
    for p in out["points"]:
        print(p["place"]["k"], p["place"]["n"], p["place"]["layout"], p["place"]["xcd_placement"],
              p["place"]["group_m"], f"{p['gap_pct']:+.2f}%", p["winner"], p["claim"])
    print("\n".join(out["notes"]))
