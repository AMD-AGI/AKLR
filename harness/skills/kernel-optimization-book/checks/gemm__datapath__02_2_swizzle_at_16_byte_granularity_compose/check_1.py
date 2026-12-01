"""gemm/datapath.md § 2 "Swizzle at 16-byte granularity, composed into the layout".

line 67 (E1): "Re-measure a swizzle change; one derived from the tile width is not automatically better. On a bf16
GEMM that fills LDS by synchronous copy, at tile_k=256, a fixed XOR swizzle ran 1011 TF/s against 417 for the one
derived from tile_k (a source comment of FlyDSL's preshuffle_gemm, PS:284-288)."
line 61: "XOR whole 16-byte slots, never elements inside a vector ... XOR-ing at element granularity scrambles the
lanes of a ds_read_b64/b128."

Kernel: aiter's FlyDSL preshuffle GEMM (aiter/ops/flydsl/kernels/preshuffle_gemm.py, the descendant of FlyDSL's
kernels/gemm/preshuffle_gemm.py of E1), copied to variants/preshuffle_gemm_swz.py with one new argument
swz_override = (mask bits, base, shift) of the A-tile LDS swizzle, in elements; nothing else changes. bf16 in/out,
B shuffle_weight (16, 16), A to LDS by synchronous copy (the bf16 path has no async copy), 2 LDS stages, no split-K.
Arms of line 67:
  "fixed XOR Swizzle(3,3,3)"            the kernel's own bf16 choice (16 B slots, 8 slots, key from offset bits 6-8)
  "tile_k-derived Swizzle(b,3,b)"       b = log2(tile_k*2/16): 16 B slots XOR (row % k_blocks16), the bf16 analog of
                                         the fp8 path's Swizzle(b,4,b) / swizzle_xor16
  "no swizzle"                          Swizzle(0,3,3)
  "fp8 path's rule on bf16"             Swizzle(b,4,b) with b = log2(tile_k*2/16): the 8-bit branch's formula taken
                                         as is for bf16 (base 4 = 16 elements = 32 B units); a guess at what E1's
                                         "derived from tile_k" arm was
At tile_k=64 the derived swizzle IS Swizzle(3,3,3), so only tile_k 128 and 256 are places.
Line 61: output SNR (dB, vs float64) of the A swizzle at element (base 0), 4 B (base 1) and 8 B (base 2) granularity.
Timed with kb.time_arms on the check's own tensors (AKLR's graph ruler, cache flushed before each call); accuracy
gate SNR >= 40 dB vs float64 (the delivered choice reads 55.6 dB).
Axes: tile_k (128, 256), output tiles against 256 CUs (128 .. 4096 tiles of 128x128), K steps per tile (4 .. 64).
"""
import importlib.util
import math
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
HERE = Path(__file__).resolve().parent
import kbcheck as kb

META = {"order": "gemm__datapath__02_2_swizzle_at_16_byte_granularity_compose",
        "page": "gemm/datapath.md", "statements": [61, 67]}
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n2304_k1536/595f5d5c86d5c218.json"
# (m, n, k, tile_m, tile_n, tile_k)
PLACES = [(8192, 8192, 8192, 128, 128, 256), (8192, 8192, 8192, 128, 128, 128),
          (512, 4096, 4096, 128, 128, 256), (2048, 4096, 4096, 128, 128, 256),
          (4096, 4096, 1024, 128, 128, 256), (512, 4096, 4096, 128, 128, 128)]


def _module():
    spec = importlib.util.spec_from_file_location("kb_preshuffle_gemm_swz", HERE / "variants" / "preshuffle_gemm_swz.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run():
    import torch
    from aiter.ops.flydsl.gemm_kernels import _run_compiled
    from aiter.ops.shuffle import shuffle_weight
    import flydsl.expr as fx

    pg = _module()
    points, notes = [], []
    clock_task = kb.Task(kb.schema_text(CLOCK, axes={"n": 2304, "k": 1536}, workloads=[{"m": 512}]))
    for m, n, k, tm, tn, tk in PLACES:
        torch.manual_seed(0)
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        ref = x.double() @ w.double().T
        wsh = shuffle_weight(w, layout=(16, 16))
        out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
        sem = torch.empty(0, dtype=torch.int32, device="cuda")
        e = torch.empty(0, device="cuda")
        args = (out.view(-1), out.view(-1), sem, x.view(-1), wsh.view(-1), e, e, e, m, n)

        def arm(swz):
            exe = pg.compile_preshuffle_gemm(N=n, K=k, tile_m=tm, tile_n=tn, tile_k=tk, in_dtype="bf16",
                                             out_dtype="bf16", swz_override=swz)
            return lambda: _run_compiled(exe, *args, fx.Stream(torch.cuda.current_stream()))

        def snr(fn):
            out.zero_()
            fn()
            torch.cuda.synchronize()
            d = out.double() - ref
            return 10 * math.log10(float((ref * ref).sum()) / max(float((d * d).sum()), 1e-300))

        b = int(math.log2(tk * 2 // 16))
        place = {"op": "gemm_bf16_preshuffle", "m": m, "n": n, "k": k, "tile": f"{tm}x{tn}x{tk}",
                 "tiles": (m // tm) * (n // tn), "k_steps": k // tk}
        name = {"fixed": "fixed XOR Swizzle(3,3,3), 16 B slots", "derived": f"tile_k-derived Swizzle({b},3,{b}), 16 B slots",
                "none": "no swizzle", "fp8rule": f"fp8 path's rule on bf16 Swizzle({b},4,{b}), 32 B slots"}
        arms = {"fixed": arm((3, 3, 3)), "derived": arm((b, 3, b)), "none": arm((0, 3, 3)), "fp8rule": arm((b, 4, b))}
        good = {}
        for label, fn in arms.items():
            s = snr(fn)
            notes.append(f"{place} {label}: snr {s:.1f} dB")
            if s >= 40:
                good[label] = fn
        if (m, n, k, tk) == (512, 4096, 4096, 256):
            good["fixed again"] = good["fixed"]
            for base, nbytes in ((0, 2), (1, 4), (2, 8)):
                s = snr(arm((3, base, 3)))
                notes.append(f"{place} Swizzle(3,{base},3) ({nbytes} B granularity): snr {s:.1f} dB")
                points.append(kb.value({**place, "swizzle_granularity_bytes": nbytes}, [s],
                                       what=f"output SNR vs float64, A swizzle XORs {nbytes} B units inside 16 B reads",
                                       unit="dB", claimed=None, line=61))
            points.append(kb.value({**place, "swizzle_granularity_bytes": 16}, [snr(good["fixed"])],
                                   what="output SNR vs float64, A swizzle XORs 16 B slots", unit="dB", claimed=None,
                                   line=61))
        r = kb.time_arms(clock_task, good)
        flops = 2.0 * m * n * k
        for label, us in r.items():
            med = sorted(us)[len(us) // 2]
            notes.append(f"{place} {label}: median {med:.1f} us = {flops / med / 1e6:.0f} TF/s")
        orig = tk == 256 and m == 8192
        for a, bb, claim in (("fixed", "derived", "a"), ("fixed", "none", None), ("fixed", "fp8rule", "a")):
            if a in r and bb in r:
                points.append(kb.point(place, r[a], r[bb], labels=(name[a], name[bb]), claim=claim,
                                       original=orig, line=67))
        if "fixed again" in r:
            points.append(kb.point(place, r["fixed"], r["fixed again"], labels=(name["fixed"], name["fixed"] + ", again"),
                                   control=True, line=67))
    for line in notes:
        print(line)
    return {"points": points, "notes": notes,
            "finding": "fixed Swizzle(3,3,3) vs tile_k-derived 16 B swizzle vs none on the bf16 sync-copy preshuffle GEMM; SNR of sub-16 B swizzles"}
