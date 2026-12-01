"""moe/grouped_scheduling.md §4 "Band width (GROUP_M) against K", line 176, the dense-GEMM evidence.

line 176: "Sweep GROUP_M past 8 and again after any tile change; the best value moved with the shape. (field, E20)
On one bf16 dense GEMM, 9 beat the values <= 8 that were tried by 1.2-5.8% at two m and 4 won at a third, where 9 was
not tried; (field, E45) a Triton GEMM kept 9 ahead on only one shape and lost to 4 or 8 by 1.3-2.7% on two others."
E20: m=2732 1.129-1.133 against 1.173-1.194 ms, m=9397 3.440-3.442 against 3.483-3.538 ms (N 7168, K 35840, FlyDSL).
E45: Triton bf16 NT, 256x256x64, contiguous-slice XCD remap: m 9397 GROUP_M 1-8 0.53-3.83% slower than 9; m 2732 4-8
within 0.3% of 9; 8192^3 8 / 4 1.53% / 1.31% faster than 9; 16384 x 7168 x 2048 4 2.66% faster.

E45's kernel family is here: aiter's Triton gemm_a16w16 (remap_xcd contiguous slices + pid_grid GROUP_SIZE_M), with
the config passed in, so GROUP_SIZE_M is the only knob between arms (outputs bit-identical, checked). E20's FlyDSL
kernel is not on this machine. Tile 256x256x64 (E45's) at every place, and the tuned default 256x128x64 (3 stages)
at m 9397 for "again after any tile change". Every point compares GROUP_M x against GROUP_M 9.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_scheduling__04_4_band_width_group_m_against_k",
        "page": "moe/grouped_scheduling.md", "statements": [176]}
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
GMS = (1, 4, 8, 9, 16)
T256 = (256, 256, 2)
T128 = (256, 128, 3)
# (m, n, k, tile)
PLACES = [(2732, 7168, 35840, T256), (9397, 7168, 35840, T256), (8192, 8192, 8192, T256),
          (16384, 7168, 2048, T256), (9397, 7168, 35840, T128), (4096, 7168, 35840, T256)]


def claim_of(m, n, k, tile, gm):
    if (n, k) == (7168, 35840) and m in (2732, 9397) and tile == T256:
        return "b"                       # E20: 9 beat every value <= 8 tried by 1.2-5.8%
    if (m, n, k) == (8192, 8192, 8192) and gm in (4, 8):
        return "a"                       # E45: 8 / 4 faster than 9
    if (m, n, k) == (16384, 7168, 2048) and gm == 4:
        return "a"                       # E45: 4 faster than 9
    return None


def run():
    import torch
    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16
    from aiter.ops.triton._triton_kernels.gemm.basic.gemm_a16w16 import compute_splitk_params
    task = kb.Task(kb.schema_text(CLOCK, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    points, notes = [], []
    for m, n, k, tile in PLACES:
        gen = torch.Generator(device="cpu").manual_seed(m + n + k)
        x = (torch.randn(m, k, generator=gen) * 0.1).to(torch.bfloat16).cuda()
        w = (torch.randn(n, k, generator=gen) * 0.1).to(torch.bfloat16).cuda()
        y = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
        bm, bn, stages = tile

        def arm(gm):
            cfg = compute_splitk_params({"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": 64,
                                         "GROUP_SIZE_M": gm, "num_warps": 8, "num_stages": stages,
                                         "waves_per_eu": 2, "matrix_instr_nonkdim": 16, "cache_modifier": None,
                                         "NUM_KSPLIT": 1}, k)
            return lambda: gemm_a16w16(x, w, dtype=torch.bfloat16, y=y, config=dict(cfg))

        tname = f"{bm}x{bn}x64"
        label = lambda gm: f"GROUP_M {gm}, Triton {tname}, contiguous-slice XCD remap"
        calls = {label(gm): arm(gm) for gm in GMS}
        control = (m, n, k, tile) == (9397, 7168, 35840, T256)
        if control:
            calls["control copy of GROUP_M 9"] = arm(9)
        ref = calls[label(9)]().clone()
        r = x[:256].float() @ w.float().T
        rel = ((ref[:256].float() - r).pow(2).sum() / r.pow(2).sum()).item()
        assert rel < 1e-4, (m, n, k, rel)
        for name, c in calls.items():
            assert torch.equal(c(), ref), name
        notes.append(f"m={m} n={n} k={k} {tname}: rel err {rel:.1e} (rows 0-255), arms bit-identical")
        times = kb.time_arms(task, calls)
        place = {"op": "gemm_bf16_dense", "m": m, "n": n, "k": k, "tile": tname,
                 "tiles": -(-m // bm) * -(-n // bn)}
        for gm in GMS:
            if gm == 9:
                continue
            claim = claim_of(m, n, k, tile, gm)
            points.append(kb.point({**place, "group_m": f"{gm} vs 9"}, times[label(gm)], times[label(9)],
                                   labels=(label(gm), label(9)), claim=claim,
                                   original=claim is not None, line=176))
        if control:
            points.append(kb.point({**place, "group_m": "9 vs 9"}, times[label(9)],
                                   times["control copy of GROUP_M 9"], labels=(label(9), "control copy of GROUP_M 9"),
                                   control=True, line=176))
        med = {gm: sorted(times[label(gm)])[len(times[label(gm)]) // 2] for gm in GMS}
        notes.append(f"m={m} n={n} k={k} {tname} medians us: " + " ".join(f"gm{g}={med[g]:.0f}" for g in GMS))
        del x, w, y
    return {"points": points, "notes": notes,
            "finding": "GROUP_M 1/4/8/16 against 9 on aiter's Triton bf16 GEMM per shape and tile; see notes"}


if __name__ == "__main__":
    out = run()
    for p in out["points"]:
        pl = p["place"]
        print(pl["m"], pl["n"], pl["k"], pl["tile"], pl["group_m"], f"{p['gap_pct']:+.2f}%", p["winner"], p["claim"])
    print("\n".join(out["notes"]))
