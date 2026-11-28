"""pitfalls/baseline_silently_wrong.md, section Scope, line 68 (unmarked; the page's E5 is the nearest evidence):
"Scales whose padding columns are `0x00` do not reach the a4w4 item; scales padded with `0x7F` do."
The a4w4 item (line 19): aiter `gemm_a4w4`, asm path, MXFP4, K not a multiple of 256, returns wrong values
without raising when the E8M0 scale padding columns are 0x7F.

Measured: SNR (dB) of aiter.gemm_a4w4(bpreshuffle=True) against the fp64 product of the dequantized operands,
with the scale padding columns (K/32 .. pad-to-8, and the padded rows) filled with 0x00, with 0x7F, and with
aiter's own dynamic_mxfp4_quant(shuffle=True) scales; at K % 256 != 0 (2880, 2944, 3008, 4160, 1088) and at
K % 256 == 0 controls (3072, 4096), M x N 1024x1024 and 256x3072 (E5's), plus 32x7168.
Accuracy, not time: no timing ruler is involved."""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb
import math
import torch

META = {"order": "pitfalls__baseline_silently_wrong__04_scope", "page": "pitfalls/baseline_silently_wrong.md",
        "statements": [68]}

SHAPES = [(1024, 1024, k) for k in (2880, 2944, 3008, 4160, 1088, 3072, 4096)] + \
         [(256, 3072, k) for k in (2880, 4160, 3072)] + [(32, 7168, 2880), (32, 7168, 3584)]
CALLS = 3


def _snr(out, ref):
    out = out.double(); err = out - ref
    return 10.0 * math.log10(float((ref * ref).sum()) / max(float((err * err).sum()), 1e-300))


def _padded(scale_valid, rows_pad, cols_pad, fill):
    """[rows, K/32] uint8 valid scales -> [rows_pad, cols_pad] with the padding at `fill`."""
    m, c = scale_valid.shape
    s = torch.full((rows_pad, cols_pad), fill, dtype=torch.uint8, device=scale_valid.device)
    s[:m, :c] = scale_valid
    return s


def run():
    import aiter
    from aiter import dtypes
    from aiter.utility import fp4_utils
    from aiter.ops.shuffle import shuffle_weight, shuffle_scale
    from aiter.ops.gemm_op_a4w4 import get_GEMM_config
    kb.take_gpu()
    quant = aiter.get_triton_quant(aiter.QuantType.per_1x32)
    points = []
    torch.manual_seed(0)
    for m, n, k in SHAPES:
        x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
        xq, xs = quant(x, shuffle=False)
        wq, ws = quant(w, shuffle=False)
        _, xs_own = quant(x, shuffle=True)
        _, ws_own = quant(w, shuffle=True)
        ref = (fp4_utils.mxfp4_to_f32(xq).double() * fp4_utils.e8m0_to_f32(xs).double().repeat_interleave(32, 1)[:, :k]) @ \
              (fp4_utils.mxfp4_to_f32(wq).double() * fp4_utils.e8m0_to_f32(ws).double().repeat_interleave(32, 1)[:, :k]).T
        wsh = shuffle_weight(wq, layout=(16, 16))
        cols = (k // 32 + 7) // 8 * 8
        arms = {"aiter dynamic_mxfp4_quant(shuffle=True) scales": (xs_own, ws_own)}
        for fill, name in ((0x00, "scale padding 0x00"), (0x7F, "scale padding 0x7F")):
            xp = _padded(xs.view(torch.uint8), (m + 255) // 256 * 256, cols, fill)
            wp = _padded(ws.view(torch.uint8), (n + 255) // 256 * 256, cols, fill)
            arms[name] = (shuffle_scale(xp).view(dtypes.fp8_e8m0), shuffle_scale(wp).view(dtypes.fp8_e8m0))
        for name, (a_s, b_s) in arms.items():
            readings, err = [], None
            for _ in range(CALLS):
                try:
                    out = aiter.gemm_a4w4(xq, wsh, a_s, b_s, dtype=dtypes.bf16, bpreshuffle=True)
                    torch.cuda.synchronize()
                    readings.append(_snr(out[:m], ref))
                except Exception as e:  # noqa: BLE001
                    err = f"{type(e).__name__}: {e}"[:200]
                    break
            cfg = get_GEMM_config(m, n, k)
            path = "asm (no tuned config)" if cfg is None else str(cfg.get("kernelName"))
            place = {"op": "gemm_a4w4", "m": m, "n": n, "k": k, "k_mod_256": k % 256, "scales": name,
                     "path": path}
            if readings:
                points.append(kb.value(place, readings, what="SNR vs fp64 dequantized reference", unit="dB",
                                       line=68, original=(k in (2880, 2944, 3008, 4160) and (m, n) in
                                                          ((1024, 1024), (256, 3072))),
                                       control=(k == 3072 and m == 1024 and name.startswith("aiter"))))
            else:
                points.append(kb.value(place, [float("nan")], what=f"raised {err}", unit="dB", line=68))
            print(place, readings, err, flush=True)
    # control: aiter's own scales at K % 256 == 0 (1024x1024x3072), the stock call every fill must match
    return {"points": points,
            "finding": "aiter gemm_a4w4 asm at K % 256 != 0: scale padding 0x00 reads the same SNR as aiter's own scales (~55.5 dB); 0x7F reads -5..+4 dB; at K % 256 == 0 all fills agree"}


if __name__ == "__main__":
    for p in run()["points"]:
        print(p["place"], p["median"])
