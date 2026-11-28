"""pitfalls/baseline_silently_wrong.md, section "Symptom" (lines 16-31).

l.19 "aiter `gemm_a4w4`, asm path, MXFP4, K not a multiple of 256, with the padding columns of the E8M0 scales at
1.0 (`0x7F`): SNR 5.9, 7.7 and 10.9 dB against the fp32 reference at K = 2880, 2944 and 3008 (E1), again on aiter
`dbd8bf5` called with `bpreshuffle=True` (E5). With those columns at 0 (`0x00`, what aiter's
`dynamic_mxfp4_quant(shuffle=True)` writes) the same call reads 55.6 dB (E5). aiter's CK path raises an error at
those K instead."
l.25 "hipBLASLt MXFP8 through `torch._scaled_mm`, K % 256 == 128 ... On torch 2.11.0+rocm10.0.0 (HIP 7.15) five
such shapes ... read 49.6 dB, bit-identical across calls, as at K % 256 == 0 (E6)." (the rocm7.2 half: not this stack)
l.29 "hipBLASLt MX GEMMs with bf16 output: 49.6 dB on MXFP4 8192^3 and on MXFP8 16384x4096x4096, where aiter
`gemm_a4w4` read 55.6 dB on the same MXFP4 problem (E3). The outputs are rounded toward zero: |out| <= |ref| on
99.4-100% of the elements (E4). An fp32 output is rejected."

The values are accuracies (SNR in dB against the fp64 product of the dequantized operands), not times: each place's
readings are N calls on the same inputs. No kernel time is read, so no control of the timer is needed; the control
here is the RNE bf16 rounding of the exact reference (the SNR a correct bf16 result reaches).
"""
import sys; sys.path.insert(0, "/exp")
import math
import kbcheck as kb

META = {"order": "pitfalls__baseline_silently_wrong__00_symptom", "page": "pitfalls/baseline_silently_wrong.md",
        "statements": [16, 19, 25, 29]}


def _snr(out, ref):
    import torch
    e = out.double() - ref
    noise = float((e * e).sum())
    return math.inf if noise == 0 else 10 * math.log10(float((ref * ref).sum()) / noise)


def _rne_snr(ref):
    return _snr(ref.to(__import__("torch").bfloat16), ref)


def _a4w4_inputs(m, n, k, seed):
    import torch
    from aiter.utility import fp4_utils
    from aiter.ops.shuffle import shuffle_weight, shuffle_scale
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=g)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=g)
    xq, xs = fp4_utils.dynamic_mxfp4_quant(x, shuffle=False)
    wq, ws = fp4_utils.dynamic_mxfp4_quant(w, shuffle=False)
    _, xs_dyn = fp4_utils.dynamic_mxfp4_quant(x, shuffle=True)
    _, ws_dyn = fp4_utils.dynamic_mxfp4_quant(w, shuffle=True)

    def deq(q, s):
        return (fp4_utils.mxfp4_to_f32(q).double()
                * fp4_utils.e8m0_to_f32(s.view(torch.uint8).repeat_interleave(32, dim=1)).double())
    ref = deq(xq, xs) @ deq(wq, ws).t()

    def padded(s, pad):
        rows, cols = s.shape
        full = torch.full(((rows + 255) // 256 * 256, (cols + 7) // 8 * 8), pad, dtype=torch.uint8, device="cuda")
        full[:rows, :cols] = s.view(torch.uint8)
        return shuffle_scale(full.view(s.dtype))
    scales = {"pad 0x7F": (padded(xs, 0x7F), padded(ws, 0x7F)),
              "pad 0x00": (padded(xs, 0x00), padded(ws, 0x00)),
              "dynamic_mxfp4_quant(shuffle=True)": (xs_dyn, ws_dyn),
              # quantize unshuffled, then aiter's own shuffle_scale on the unpadded scales (it pads with 0x7F)
              "shuffle_scale(dynamic_mxfp4_quant(shuffle=False))": (shuffle_scale(xs), shuffle_scale(ws))}
    # whether aiter's own shuffled scales are the 0x00-padded ones, byte for byte
    same = bool(torch.equal(xs_dyn.view(torch.uint8), scales["pad 0x00"][0].view(torch.uint8))
                and torch.equal(ws_dyn.view(torch.uint8), scales["pad 0x00"][1].view(torch.uint8)))
    return xq, shuffle_weight(wq, layout=(16, 16)), wq, scales, ref, same


def _a4w4(points, m, n, k, calls=3, original=False):
    import torch, aiter
    xq, wsh, wq, scales, ref, same = _a4w4_inputs(m, n, k, seed=k + m)
    place0 = {"op": "gemm_a4w4", "m": m, "n": n, "k": k, "k_mod_256": k % 256}
    note = {}
    for label, (sa, sb) in scales.items():
        reads, err = [], None
        for _ in range(calls):
            try:
                out = aiter.gemm_a4w4(xq, wsh, sa, sb, bpreshuffle=True)
                torch.cuda.synchronize()
                reads.append(_snr(out[:m, :n], ref))
            except Exception as ex:  # noqa: BLE001
                err = str(ex)[:120]
                break
        if reads:
            claimed = None
            if k % 256 == 0 or label in ("pad 0x00", "dynamic_mxfp4_quant(shuffle=True)"):
                claimed = 55.6
            points.append(kb.value({**place0, "scale_padding": label, "path": "gemm_a4w4 bpreshuffle=True (asm, untuned)"},
                                   reads, what="SNR vs fp64 dequant reference", unit="dB", claimed=claimed, tolerance_pct=2.0,
                                   original=original and k in (2880, 2944, 3008), line=19,
                                   min_db=min(reads), max_db=max(reads)))
        note[label] = err
    # the CK path at the same K
    try:
        out = torch.empty(((m + 31) // 32 * 32, n), dtype=torch.bfloat16, device="cuda")
        sa, sb = scales["dynamic_mxfp4_quant(shuffle=True)"]
        aiter.gemm_a4w4_blockscale(xq, wq, sa, sb, out, splitK=0)
        torch.cuda.synchronize()
        ck = f"ran, SNR {_snr(out[:m, :n], ref):.2f} dB"
    except Exception as ex:  # noqa: BLE001
        ck = "raised: " + str(ex)[:100]
    points.append(kb.value({**place0, "path": "gemm_a4w4_blockscale (CK)"}, [1.0 if ck.startswith("raised") else 0.0],
                           what="CK path raised (1) or ran (0)", unit="count", line=19, ck=ck))
    points.append(kb.value({**place0, "what": "aiter's shuffled scales equal the 0x00-padded ones"}, [1.0 if same else 0.0],
                           what="byte-identical (1) or not (0)", unit="count", line=19))
    return ref


def _mx_operands(m, n, k, fmt, seed):
    import torch
    from aiter.utility import fp4_utils
    g = torch.Generator(device="cuda").manual_seed(seed)
    sa = torch.randint(122, 132, (m, k // 32), device="cuda", dtype=torch.uint8, generator=g)
    sb = torch.randint(122, 132, (n, k // 32), device="cuda", dtype=torch.uint8, generator=g)
    if fmt == "mxfp8":
        a = (torch.randn(m, k, device="cuda", generator=g) * 4).to(torch.float8_e4m3fn)
        b = (torch.randn(n, k, device="cuda", generator=g) * 4).to(torch.float8_e4m3fn)
        av, bv = a.double(), b.double()
    else:
        a = torch.randint(0, 256, (m, k // 2), device="cuda", dtype=torch.uint8, generator=g)
        b = torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8, generator=g)
        av, bv = fp4_utils.mxfp4_to_f32(a).double(), fp4_utils.mxfp4_to_f32(b).double()
        a, b = a.view(torch.float4_e2m1fn_x2), b.view(torch.float4_e2m1fn_x2)
    ref = (av * torch.exp2(sa.double() - 127).repeat_interleave(32, dim=1)) @ \
          (bv * torch.exp2(sb.double() - 127).repeat_interleave(32, dim=1)).t()
    return a, b, sa.view(torch.float8_e8m0fnu), sb.view(torch.float8_e8m0fnu), ref


def _scaled_mm(points, m, n, k, fmt, line, calls, original=False):
    import torch
    a, b, sa, sb, ref = _mx_operands(m, n, k, fmt, seed=m + n + k)
    place = {"op": "torch._scaled_mm (hipBLASLt)", "format": fmt, "m": m, "n": n, "k": k, "k_mod_256": k % 256,
             "out": "bf16"}
    outs = [torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16) for _ in range(calls)]
    torch.cuda.synchronize()
    reads = [_snr(o, ref) for o in outs]
    identical = sum(bool(torch.equal(o, outs[0])) for o in outs)
    points.append(kb.value(place, reads, what="SNR vs fp64 dequant reference", unit="dB", claimed=49.6, tolerance_pct=2.0,
                           original=original, line=line, calls_bit_identical_to_first=f"{identical}/{calls}",
                           rne_bf16_of_reference_db=round(_rne_snr(ref), 3)))
    if line == 25:
        points.append(kb.value({**place, "what": "calls bit-identical to the first"}, [float(identical)],
                               what=f"of {calls} calls", unit="count", claimed=float(calls), line=25))
    o = outs[0].double()
    toward_zero = float((o.abs() <= ref.abs()).double().mean()) * 100
    rtz = ref.float().view(torch.int32).bitwise_and(-65536).view(torch.float32)  # truncation of fp32 to bf16
    equal_rtz = float((o == rtz.double()).double().mean()) * 100
    equal_rne = float((o == ref.to(torch.bfloat16).double()).double().mean()) * 100
    if line == 29:
        points.append(kb.value({**place, "what": "|out| <= |ref|"}, [toward_zero], what="share of elements",
                               unit="%", claimed=99.7, original=original, line=29,
                               equal_to_truncation_pct=round(equal_rtz, 2), equal_to_rne_pct=round(equal_rne, 2)))
    del outs, ref
    torch.cuda.empty_cache()
    return toward_zero


def run():
    import torch
    kb.take_gpu()
    points = []
    # l.19: E5's places (1024x1024, 256x3072 at K 2880/2944/3008/4160) and K % 256 == 0 beside them; other m/n and K
    for m, n in ((1024, 1024), (256, 3072)):
        for k in (2880, 2944, 3008, 4160, 3072, 4096):
            _a4w4(points, m, n, k, original=True)
    for m, n, k in ((32, 1024, 2880), (4096, 4096, 2944), (4096, 4096, 7232), (1024, 1024, 320)):
        _a4w4(points, m, n, k)
    torch.cuda.empty_cache()
    # l.25: E6's places and K % 256 in {0, 64, 128, 192}; MXFP4 at K % 256 == 128 beside them
    for m, n, k in ((4096, 4096, 2944), (8192, 5120, 2944), (8192, 5120, 4224), (4096, 4096, 3072),
                    (4096, 4096, 3200), (1024, 1024, 1152), (256, 1024, 384)):
        _scaled_mm(points, m, n, k, "mxfp8", 25, calls=8, original=(m, n, k) in ((4096, 4096, 2944), (8192, 5120, 4224)))
    _scaled_mm(points, 4096, 4096, 2944, "mxfp4", 25, calls=8)
    for k in (2880, 3008):  # K % 256 == 64 / 192: torch refuses K % 128 != 0 before hipBLASLt runs
        a, b, sa, sb, _ = _mx_operands(512, 512, k, "mxfp8", 0)
        try:
            torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
            why = "accepted"
        except Exception as ex:  # noqa: BLE001
            why = str(ex).splitlines()[0][:120]
        points.append(kb.value({"op": "torch._scaled_mm (hipBLASLt)", "format": "mxfp8", "m": 512, "n": 512, "k": k,
                                "k_mod_256": k % 256, "out": "bf16"}, [0.0 if why == "accepted" else 1.0],
                               what="rejected (1) or accepted (0)", unit="count", line=25, error=why))
    # l.29: E3's places, and smaller ones; aiter on the same MXFP4 8192^3 problem is in E3 too
    _scaled_mm(points, 8192, 8192, 8192, "mxfp4", 29, calls=2, original=True)
    _scaled_mm(points, 16384, 4096, 4096, "mxfp8", 29, calls=2, original=True)
    _scaled_mm(points, 1024, 1024, 1024, "mxfp4", 29, calls=2)
    _scaled_mm(points, 1024, 1024, 1024, "mxfp8", 29, calls=2)
    _scaled_mm(points, 128, 7168, 512, "mxfp8", 29, calls=2)  # torch wants M padded to 128 for the scales
    ref = _a4w4(points, 8192, 8192, 8192, calls=2)
    points.append(kb.value({"op": "control: RNE bf16 of the exact product", "m": 8192, "n": 8192, "k": 8192,
                            "format": "mxfp4 (aiter-quantized randn)"}, [_rne_snr(ref)], what="SNR", unit="dB",
                           line=29, control=True))
    a, b, sa, sb, _ = _mx_operands(256, 256, 512, "mxfp8", 0)
    try:
        torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
        rejected = 0.0
    except Exception:  # noqa: BLE001
        rejected = 1.0
    points.append(kb.value({"op": "torch._scaled_mm (hipBLASLt)", "format": "mxfp8", "m": 256, "n": 256, "k": 512,
                            "out": "fp32"}, [rejected], what="fp32 output rejected (1) or accepted (0)", unit="count",
                           claimed=1.0, line=29))
    return {"points": points, "finding": "aiter gemm_a4w4 (asm) at K % 256 != 0 returns -10..+4.5 dB with 0x7F scale "
            "padding (what aiter's own shuffle_scale writes) and 55.1-55.6 dB with 0x00 padding (what "
            "dynamic_mxfp4_quant(shuffle=True) writes), never raising; CK raises there. hipBLASLt MX via "
            "torch._scaled_mm on rocm10 reads 49.6 dB at every K % 128 == 0 shape, bit-identical across calls, "
            "rejects K % 128 != 0 and fp32 output, and its bf16 output equals the truncation of the exact "
            "result on 98.9-100% of elements (RNE ceiling 55.6 dB)."}
