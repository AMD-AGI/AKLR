"""pitfalls/baseline_silently_wrong.md, section "How to detect", line 52:
  "Do not take a hipBLASLt MX output as the reference for an MX kernel: it is itself 49.6 dB from the fp32 result (E3)."
E3: torch._scaled_mm MXFP4 8192^3 49.603 dB, MXFP8 16384x4096x4096 49.605 dB (bf16 output); aiter a4w4 55.600 dB.
Page line 31 (E4) explains it: hipBLASLt rounds the bf16 output toward zero.

Measured here: torch._scaled_mm (hipBLASLt) MXFP4 / MXFP8 with bf16 output, SNR in dB against the fp64 product of
the dequantized operands, three calls per place, at the two original shapes and at shapes across m (decode-size m=16
to 16384), K % 256 (0 / 128) and the operand distribution. Beside it, at each place, the SNR the same fp64 product
reads after rounding to bf16 to nearest even (what a correctly rounded kernel can at best read) and toward zero
(what the statement's 49.6 dB is, if E4's explanation holds). One timing control (the same call under two labels).
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "pitfalls__baseline_silently_wrong__02_how_to_detect", "page": "pitfalls/baseline_silently_wrong.md",
        "statements": [52]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
FP4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]

# (format, m, n, k, data, original)
PLACES = [
    ("mxfp4", 8192, 8192, 8192, "uniform codes, scales 2^-3..2^2", True),
    ("mxfp8", 16384, 4096, 4096, "normal, scales 2^-3..2^2", True),
    ("mxfp8", 4096, 4096, 2944, "normal, scales 2^-3..2^2", False),     # K % 256 == 128
    ("mxfp4", 4096, 4096, 2944, "uniform codes, scales 2^-3..2^2", False),
    ("mxfp8", 128, 4096, 7168, "normal, scales 2^-3..2^2", False),      # smallest m hipBLASLt MX took here (16-64 raise)
    ("mxfp4", 128, 7168, 2048, "uniform codes, scales 2^-3..2^2", False),
    ("mxfp8", 512, 512, 512, "normal, scales 2^-3..2^2", False),
    ("mxfp8", 2048, 2048, 2048, "normal x 4 heavy tail, scales 2^-20..2^20", False),
]


def operands(fmt, rows, k, data, gen):
    import torch
    wide = "heavy" in data
    lo, hi = (107, 148) if wide else (124, 130)
    scales = torch.randint(lo, hi, (rows, k // 32), device="cuda", dtype=torch.uint8, generator=gen)
    s = torch.exp2(scales.double() - 127).repeat_interleave(32, 1)
    if fmt == "mxfp8":
        x = torch.randn(rows, k, device="cuda", generator=gen)
        if wide:
            x = x * torch.exp2(torch.randn(rows, k, device="cuda", generator=gen) * 2)
        q = x.clamp(-448, 448).to(torch.float8_e4m3fn)
        deq = q.double() * s
    else:
        raw = torch.randint(0, 256, (rows, k // 2), device="cuda", dtype=torch.uint8, generator=gen)
        table = torch.tensor(FP4, device="cuda", dtype=torch.float64)
        vals = torch.stack([table[(raw & 0xF).long()], table[(raw >> 4).long()]], dim=-1).reshape(rows, k)
        q = raw.view(torch.float4_e2m1fn_x2)
        deq = vals * s
    return q, scales.view(torch.float8_e8m0fnu), deq


def snr(out, ref):
    import torch
    e = out.double() - ref
    return float(10 * torch.log10((ref * ref).sum() / (e * e).sum()))


def bf16_rtz(ref):
    import torch
    f = ref.float().contiguous()
    bits = f.view(torch.int32) & ~0xFFFF          # drop the low 16 bits of fp32: toward zero (fp32 step first)
    return bits.view(torch.float32)


def run():
    import torch
    from aiter.ops.gemm_op_a4w4 import gemm_a4w4
    from aklr.core.contract.semantics._layouts import E8M0Scales, Preshuffle
    global PRESHUFFLE, SCALES
    PRESHUFFLE = Preshuffle(tile=(16, 16))                                    # aiter shuffle_weight 16x16
    SCALES = E8M0Scales(block_size=32, pad_to=(256, 8), shuffled=True)        # as dynamic_mxfp4_quant(shuffle=True)
    points, notes = [], []
    gen = torch.Generator(device="cuda")
    with kb.card():
        for i, (fmt, m, n, k, data, original) in enumerate(PLACES):
            gen.manual_seed(1000 + i)
            a, sa, da = operands(fmt, m, k, data, gen)
            b, sb, db = operands(fmt, n, k, data, gen)
            ref = da @ db.t()
            del da, db
            outs, raised = [], None
            for _ in range(3):
                try:
                    outs.append(torch._scaled_mm(a, b.t(), sa, sb, out_dtype=torch.bfloat16))
                except Exception as ex:
                    raised = str(ex)[:200]
                    break
            torch.cuda.synchronize()
            place = {"op": "mx_gemm", "format": fmt, "m": m, "n": n, "k": k, "k_mod_256": k % 256, "data": data,
                     "out": "bf16", "library": "hipBLASLt via torch._scaled_mm", "reference": "fp64 of dequantized"}
            if raised:
                notes.append(f"{fmt} {m}x{n}x{k}: raised {raised}")
                continue
            vals = [snr(o, ref) for o in outs]
            same = all(torch.equal(outs[0], o) for o in outs[1:])
            toward_zero = float((outs[0].double().abs() <= ref.abs()).double().mean())
            points.append(kb.value(place, vals, what="SNR of hipBLASLt bf16 output", claimed=49.6, unit="dB",
                                   tolerance_pct=1.0, original=original, line=52, bit_identical=same,
                                   frac_abs_out_le_abs_ref=toward_zero))
            rne_out = ref.to(torch.bfloat16)
            rne = snr(rne_out, ref)
            # what a correctly rounded kernel reads when the hipBLASLt output is taken as its reference
            points.append(kb.value({**place, "arm": "bf16 nearest-even product, judged against hipBLASLt output"},
                                   [snr(rne_out, outs[0])], what="SNR of a correct kernel against hipBLASLt", unit="dB",
                                   line=52))
            if fmt == "mxfp4":                         # aiter's asm gemm_a4w4 on the same operands, aiter's layouts
                got = gemm_a4w4(a.view(torch.uint8), PRESHUFFLE.encode(b.view(torch.uint8)),
                                SCALES.encode(sa.view(torch.uint8)), SCALES.encode(sb.view(torch.uint8)),
                                dtype=torch.bfloat16)[:m, :n]
                points.append(kb.value({**place, "arm": "aiter gemm_a4w4 asm, scales padded 0x00"}, [snr(got, ref)],
                                       what="SNR of aiter gemm_a4w4 bf16 output", unit="dB", line=52))
            if (m, n, k) in ((16384, 4096, 4096), (512, 512, 512)):
                half = torch._scaled_mm(a, b.t(), sa, sb, out_dtype=torch.float16)
                points.append(kb.value({**place, "out": "fp16"}, [snr(half, ref)],
                                       what="SNR of hipBLASLt fp16 output", unit="dB", line=52))
                points.append(kb.value({**place, "out": "fp16", "arm": "fp64 product rounded to fp16, nearest even"},
                                       [snr(ref.to(torch.float16), ref)], what="SNR of a correctly rounded fp16 output",
                                       unit="dB", line=52))
            rtz = snr(bf16_rtz(ref), ref)
            points.append(kb.value({**place, "arm": "fp64 product rounded to bf16, nearest even"}, [rne],
                                   what="SNR of a correctly rounded bf16 output", unit="dB", line=52))
            points.append(kb.value({**place, "arm": "fp64 product rounded to bf16, toward zero"}, [rtz],
                                   what="SNR of a bf16 output rounded toward zero", unit="dB", line=52))
            del rne_out
            notes.append(f"{fmt} {m}x{n}x{k} {data}: hipBLASLt {min(vals):.3f}-{max(vals):.3f} dB, bit-identical "
                         f"{same}, |out|<=|ref| {100*toward_zero:.1f}%, RNE {rne:.3f} dB, RTZ {rtz:.3f} dB")
            del a, b, sa, sb, ref, outs
            torch.cuda.empty_cache()
        x, sx, _ = operands("mxfp8", 512, 512, "normal", gen)
        try:
            torch._scaled_mm(x, x.t(), sx, sx, out_dtype=torch.float32)
            notes.append("fp32 output accepted")
        except Exception as ex:
            notes.append(f"fp32 output rejected: {str(ex)[:100]}")
        for fmt in ("mxfp8", "mxfp4"):                 # decode-size m: does hipBLASLt MX take it at all?
            x, sx, dx = operands(fmt, 32, 7168, "normal", gen)
            w, sw, dw = operands(fmt, 4096, 7168, "normal", gen)
            try:
                torch._scaled_mm(x, w.t(), sx, sw, out_dtype=torch.bfloat16)
                notes.append(f"{fmt} m=32 n=4096 k=7168 accepted by hipBLASLt")
            except Exception as ex:
                notes.append(f"{fmt} m=32 n=4096 k=7168 raised by hipBLASLt: {str(ex).splitlines()[0][:60]}")
            if fmt == "mxfp4":
                got = gemm_a4w4(x.view(torch.uint8), PRESHUFFLE.encode(w.view(torch.uint8)),
                                SCALES.encode(sx.view(torch.uint8)), SCALES.encode(sw.view(torch.uint8)),
                                dtype=torch.bfloat16)[:32]
                points.append(kb.value({"op": "mx_gemm", "format": fmt, "m": 32, "n": 4096, "k": 7168,
                                        "arm": "aiter gemm_a4w4 asm, scales padded 0x00", "out": "bf16"},
                                       [snr(got, dx @ dw.t())], what="SNR of aiter gemm_a4w4 bf16 output",
                                       unit="dB", line=52))
    # the ruler's control: the same hipBLASLt MXFP8 call under two labels, 4096x4096x4096
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    with kb.card():
        gen.manual_seed(7)
        a, sa, _ = operands("mxfp8", 4096, 4096, "normal", gen)
        b, sb, _ = operands("mxfp8", 4096, 4096, "normal", gen)
    call = lambda: torch._scaled_mm(a, b.t(), sa, sb, out_dtype=torch.bfloat16)
    t = kb.time_arms(task, {"one": call, "two": call})
    points.append(kb.point({"op": "mx_gemm", "format": "mxfp8", "m": 4096, "n": 4096, "k": 4096,
                            "library": "hipBLASLt via torch._scaled_mm"}, t["one"], t["two"],
                           labels=("scaled_mm", "scaled_mm again"), control=True, line=52))
    return {"points": points, "notes": notes,
            "finding": "; ".join(notes)}
