"""gemm/grid_pricing.md §3 "Asymmetric operand widths: the best tile is not square".

line 237: "the optimum is tile_m : tile_n = B_col_bytes : A_row_bytes ... 256x384 beat 256x256 on each of the four
shapes it was tried on ... 128x512 lost 13.9%" (E15, E16)
line 249: "On two shapes run at tile_m = 128, widening only tile_n (128x256 -> 128x384, which the traffic formula ranks
better) made them 4-9% slower; the ratio's own tile, 256x384, cut the same two shapes' time by 16-19%" (E17, E18)

The evidence kernel (Turbo A6W4: MXFP6 A, MXFP4 B, training forward GEMM) is in no repository here. The relation is
general, so it is measured on aiter's Triton gemm_a8wfp4: fp8 A (128 B per 128-K row) x MXFP4 B (64 B per 128-K
column), for which the formula gives tile_m : tile_n = 64 : 128 = 1 : 2. Triton tiles are powers of two, so the arms
are 64x128, 64x256, 128x128, 128x256 (the ratio tile, also aiter's default), 256x128 (inverted, same area) and
256x256 (8 warps so the accumulator fits; every other arm 4 warps). Everything else is aiter's default config
(BLOCK_K 128, GROUP_M 16, 2 stages, waves_per_eu 2, mfma 16, no split-K). Each arm's output is checked against a
float32 reference of the dequantized operands before it is timed.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__grid_pricing__03_3_asymmetric_operand_widths_the_best_til", "page": "gemm/grid_pricing.md",
        "statements": [237, 249]}

CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
SHAPES = [  # m, n, k
    (8192, 3072, 12288),   # E17/E18 fc2
    (8192, 3072, 3072),    # E17/E18 out_proj
    (16384, 21504, 3072),  # E15 linear1
    (512, 3072, 3072),     # fewer tiles than CUs at every arm but 64x128
    (8192, 1024, 2048),    # B 1 MiB: fits L2
]
TILES = {"64x128": (64, 128, 4), "64x256": (64, 256, 4), "128x128": (128, 128, 4), "128x256": (128, 256, 4),
         "256x128": (256, 128, 4), "256x256": (256, 256, 8)}


def inputs(m, n, k):
    import torch
    g = torch.Generator(device="cuda").manual_seed(0)
    x = (torch.randn(m, k, device="cuda", generator=g) * 2).to(torch.float8_e4m3fn)
    xs = torch.rand(m, 1, device="cuda", generator=g) + 0.5
    w = torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8, generator=g)
    ws = torch.randint(122, 130, (n, k // 32), device="cuda", dtype=torch.uint8, generator=g)
    return x, xs, w, ws


def reference(x, xs, w, ws):
    import torch
    from aiter.utility.fp4_utils import mxfp4_to_f32, e8m0_to_f32
    wf = mxfp4_to_f32(w.clone()) * e8m0_to_f32(ws.clone()).repeat_interleave(32, dim=-1)
    return (x.float() * xs) @ wf.T


def snr(out, ref):
    import torch
    err = (out.float() - ref).pow(2).mean()
    return float(10 * torch.log10(ref.pow(2).mean() / err)) if err > 0 else float("inf")


def run():
    import torch
    from aiter.ops.triton.gemm.basic.gemm_a8wfp4 import gemm_a8wfp4
    task = kb.Task(kb.schema_text(CLOCK, axes={"n": 1024, "k": 7168}, workloads=[{"m": 64}]))
    points, notes = [], []
    for m, n, k in SHAPES:
        x, xs, w, ws = inputs(m, n, k)
        ref = reference(x, xs, w, ws)
        arms = {}
        for label, (bm, bn, warps) in TILES.items():
            cfg = {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 16,
                   "num_warps": warps, "num_stages": 2, "waves_per_eu": 2, "matrix_instr_nonkdim": 16,
                   "cache_modifier": None, "NUM_KSPLIT": 1, "SPLITK_BLOCK_SIZE": 2 * k}
            y = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
            fn = (lambda y=y, cfg=cfg: gemm_a8wfp4(x, w, y, xs, ws, torch.bfloat16, dict(cfg)))
            fn(); torch.cuda.synchronize()
            s = snr(y, ref)
            notes.append(f"{m}x{n}x{k} {label} snr {s:.1f} dB")
            assert s > 30, f"{label} at {m}x{n}x{k}: snr {s:.1f} dB"
            arms[label] = fn
        del ref
        arms["128x256 again"] = arms["128x256"]
        t = kb.time_arms(task, arms)
        place = {"op": "gemm_a8wfp4", "m": m, "n": n, "k": k}
        P = lambda a, b, claim, line, **kw: points.append(kb.point(
            dict(place), t[a], t[b], labels=(f"{a} tile", f"{b} tile"), claim=claim, line=line, original=False, **kw))
        # 237: the ratio tile (1:2 here) against the inverted tile of equal area and against square tiles
        P("128x256", "256x128", "a", 237)
        P("128x256", "128x128", "a", 237)
        P("128x256", "256x256", "a", 237)
        # 249: widening only tile_n at the small tile_m (ranked better by the formula) is slower ...
        P("64x256", "64x128", "b", 249)
        # ... and the ratio tile at the larger tile_m beats the old small tile
        P("128x256", "64x128", "a", 249)
        if (m, n, k) == SHAPES[0]:
            P("128x256", "128x256 again", None, 237, control=True)
        for label in TILES:
            points.append(kb.value(dict(place, tile=label), t[label], what=f"time of a8wfp4 {label}", line=237))
    return {"points": points, "finding": "; ".join(notes)}
