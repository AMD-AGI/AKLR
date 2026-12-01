"""flydsl/gemm.md, mainloop §8 "FlyDSL's own GEMM kernels (v0.3.2)", unmarked statements (no evidence ids):

L197 "They handle no K tail (K must be a multiple of the K tile), and the caller picks the configuration."
L204 "A16 gemm_a16w16 ... split-K by atomics (not bitwise reproducible)"
L210 "The A tile (tile_m*tile_k*elem_bytes) must be a multiple of 4096 B; PS raises ValueError otherwise (PS:190),
      since the copy would leave the tail unloaded."

The files the page names (FlyDSL v0.3.2 kernels/gemm/*.py) are not on this machine; FlyDSL 0.5.0 ships no kernels.
What runs here are aiter's descendants: aiter/ops/flydsl/kernels/preshuffle_gemm.py (PS) and
gemm_a16w16_gfx950.py (A16). This check runs them as functions (behaviour, not speed):
  - PS fp8 at A tiles of 1024, 2048, 4096 B: does it raise, and is the output right (rel. Frobenius error vs fp32
    torch on the same fp8 inputs; the 4096-B tile's own error is the bound)?
  - K tail: K=4160 with tile_k=128 (PS) and K=4128 with block_k=64 (A16): 1 = rejected before launch.
  - A16 split_k 1/4/8 run 10 times on the same inputs: number of distinct bit patterns of the output.
Plus the ruler control (A16 split_k=1 under two labels) and one timing of A16 split_k=1 vs 4 at m=64 n=1024 k=8192.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb
import torch

META = {"order": "flydsl__gemm__15_mainloop_8_flydsl_s_own_gemm_kernels_v0_", "page": "flydsl/gemm.md",
        "statements": [197, 204, 210]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k4096/8558eb8e9b001462.json"


def _ps(m, n, k, tm, tn, tk):
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility import dtypes
    from aiter.ops.flydsl.gemm_kernels import flydsl_preshuffle_gemm_a8
    g = torch.Generator(device="cuda").manual_seed(0)
    x = (torch.randn(m, k, device="cuda", generator=g) * 0.5).to(dtypes.fp8)
    w = (torch.randn(n, k, device="cuda", generator=g) * 0.5).to(dtypes.fp8)
    xs = torch.ones(m, 1, device="cuda"); ws = torch.ones(1, n, device="cuda")
    out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    ref = x.float() @ w.float().t()
    try:
        flydsl_preshuffle_gemm_a8(x, shuffle_weight(w, layout=(16, 16)), xs, ws, out, tm, tn, tk)
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {str(e)[:120]}"
    return ((out.float() - ref).norm() / ref.norm()).item(), "ran"


def _a16_inputs(m, n, k):
    g = torch.Generator(device="cuda").manual_seed(1)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=g)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=g).t()   # K x N, column-major ("nt")
    return a, b


def _a16(a, b, sk, bk=64):
    from aiter.ops.flydsl.kernels.gemm_a16w16_gfx950 import gemm_a16w16
    return gemm_a16w16(a, b, layout="nt", user_kwargs={"split_k": sk, "block_m": 64, "block_n": 64, "block_k": bk,
                                                       "use_half_tile_interleaved": False})


def run():
    points, notes = [], []

    # L210: A-tile bytes vs 4096
    m, n, k = 64, 1024, 4096
    errs = {}
    for tm, tn, tk in ((16, 64, 64), (16, 64, 128), (16, 64, 256), (32, 64, 128)):
        err, how = _ps(m, n, k, tm, tn, tk)
        a_tile = tm * tk
        errs[a_tile] = err
        notes.append(f"PS fp8 tile {tm}x{tn}x{tk} (A tile {a_tile} B): {how}" + (f", relerr {err:.5f}" if err else ""))
        place = {"op": "gemm", "m": m, "n": n, "k": k, "dtype": "fp8", "kernel": "aiter PS", "tile_m": tm,
                 "tile_n": tn, "tile_k": tk, "a_tile_bytes": a_tile}
        if a_tile % 4096 == 0:   # the statement says: runs
            points.append(kb.value(place, [0.0 if err is None else 1.0], what="PS ran (1) or raised (0)",
                                   claimed=1.0, unit="flag", tolerance_pct=0.0, line=210))
        else:                    # the statement says: raises ValueError
            points.append(kb.value(place, [1.0 if err is None else 0.0], what="PS raised (1) or ran (0)",
                                   claimed=1.0, unit="flag", tolerance_pct=0.0, line=210))
        if err is not None:
            points.append(kb.value(place, [err], what="PS output rel. Frobenius error vs fp32 torch", unit="relerr",
                                   line=210))

    # L197: K tail
    err, how = _ps(64, 1024, 4160, 16, 64, 128)
    notes.append(f"PS K=4160 tile_k=128: {how}")
    points.append(kb.value({"op": "gemm", "m": 64, "n": 1024, "k": 4160, "kernel": "aiter PS", "tile_k": 128},
                           [1.0 if err is None else 0.0], what="K tail rejected (1) or accepted (0)", claimed=1.0,
                           unit="flag", tolerance_pct=0.0, line=197))
    a, b = _a16_inputs(64, 1024, 4128)
    try:
        _a16(a, b, 1); torch.cuda.synchronize(); rejected = 0.0; how = "ran"
    except (AssertionError, ValueError) as e:
        rejected = 1.0; how = f"{type(e).__name__}: {str(e)[:120]}"
    notes.append(f"A16 K=4128 block_k=64: {how}")
    points.append(kb.value({"op": "gemm", "m": 64, "n": 1024, "k": 4128, "kernel": "aiter A16", "block_k": 64},
                           [rejected], what="K tail rejected (1) or accepted (0)", claimed=1.0, unit="flag",
                           tolerance_pct=0.0, line=197))

    # L204: split-K by atomics is not bitwise reproducible
    m, n, k = 64, 1024, 8192
    a, b = _a16_inputs(m, n, k)
    ref = a.float() @ b.float()
    for sk in (1, 4, 8):
        outs = []
        for _ in range(10):
            outs.append(_a16(a, b, sk).clone()); torch.cuda.synchronize()
        distinct = len({o.view(torch.int16).cpu().numpy().tobytes() for o in outs})
        err = ((outs[0].float() - ref).norm() / ref.norm()).item()
        notes.append(f"A16 split_k={sk}: {distinct}/10 distinct outputs, relerr {err:.5f}")
        place = {"op": "gemm", "m": m, "n": n, "k": k, "kernel": "aiter A16", "split_k": sk}
        points.append(kb.value(place, [float(distinct)], what="distinct output bit patterns in 10 calls",
                               claimed=1.0 if sk == 1 else None, unit="count", tolerance_pct=0.0, line=204))

    # ruler control and split-K 1 vs 4 timing at the same place
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
    t = kb.time_arms(task, {"a16_sk1": lambda: _a16(a, b, 1), "a16_sk1_again": lambda: _a16(a, b, 1),
                            "a16_sk4": lambda: _a16(a, b, 4)})
    place = {"op": "gemm", "m": m, "n": n, "k": k, "kernel": "aiter A16 64x64x64"}
    points.append(kb.point(place, t["a16_sk1"], t["a16_sk1_again"], labels=("A16 no split", "A16 no split"),
                           control=True, line=204))
    points.append(kb.point(place, t["a16_sk1"], t["a16_sk4"], labels=("A16 no split", "A16 split-K 4 atomics"),
                           claim=None, line=204))
    return {"points": points, "finding": "; ".join(notes)}
